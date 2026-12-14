# SPDX-License-Identifier: Apache-2.0
"""OffloadingWorker moving KV chunks between ``KVCacheStorage`` and the host pool.

Upstream resolves blocks to device pointers; the worker turns those back into
block ids and moves whole pages of ``storage.pages``, the regions of vLLM's KV
allocation, through MLX. Loads write with the native scatter, as
``KVCacheStorage.copy_blocks`` does: an MLX index-assign on a page view never
reaches the buffer.

Stores copy synchronously. The host pool is what the disk tier reads, so the
bytes are in place before ``submit_store`` returns.

Loads schedule the scatter on MLX's default stream, which is also the forward
stream, and return without waiting. The overlap is that GPU read against later
CPU work, not against the model's forward. ``get_finished`` reports a load
only after the scatter's fence has signaled, and ``wait`` blocks until the
jobs a same-step read needs are in that state.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.v1.kv_offload.shared_region import MetalSharedOffloadRegion

logger = init_logger(__name__)

# Caps the transient one gather or scatter holds.
_SLICE_BYTES = 256 << 20


def _await_load_fences(fences: list[mx.array]) -> None:
    """Block until these scheduled arrays are available.

    ``mx.async_eval`` has already committed them. ``mx.eval`` on an array that
    is no longer unscheduled only waits for its event.
    """
    if fences:
        mx.eval(*fences)


@dataclass
class _Done:
    result: TransferResult


@dataclass
class _PendingLoad:
    """One load whose tail slice is scheduled and not yet signaled.

    ``rows`` are the ``mx.array`` buffers the scatter kernel reads. Fancy
    indexing has already copied the host-pool rows, so the pool may be reused;
    these arrays may not be dropped until ``ready`` is set, which is after
    ``_await_load_fences`` returns.
    """

    job_id: int
    rows: list[mx.array]
    fences: list[mx.array]
    num_bytes: int
    started: float
    ready: threading.Event = field(default_factory=threading.Event)
    success: bool = False
    finished_at: float = 0.0

    def to_result(self) -> TransferResult:
        if not self.success:
            return TransferResult(job_id=self.job_id, success=False)
        return TransferResult(
            job_id=self.job_id,
            success=True,
            transfer_size=self.num_bytes,
            transfer_time=self.finished_at - self.started,
        )


@dataclass
class _ScheduledSlice:
    rows: list[mx.array]
    fences: list[mx.array]
    num_bytes: int

    def release(self) -> None:
        self.rows.clear()
        self.fences.clear()


class MetalKVOffloadWorker(OffloadingWorker):
    """Moves KV chunks between the MLX-backed KV storage and the host pool."""

    def __init__(
        self,
        storage: KVCacheStorage,
        kv_caches: CanonicalKVCaches,
        *,
        blocks_per_chunk: int,
        num_cpu_chunks: int,
        region: MetalSharedOffloadRegion,
        kv_bytes_per_chunk: int,
    ) -> None:
        if region.num_chunks != num_cpu_chunks:
            raise ValueError(
                f"region has {region.num_chunks} chunks, expected {num_cpu_chunks}"
            )
        self.storage = storage
        # The caches upstream resolves this worker's device pointers against.
        self.kv_caches = kv_caches
        self.blocks_per_chunk = blocks_per_chunk
        self.num_cpu_chunks = num_cpu_chunks
        self.region: MetalSharedOffloadRegion | None = region
        # Submission order. Stores are already done; a load stays until its
        # fence has signaled. ``get_finished`` may emit a later store while an
        # earlier load is still open, and it will not emit a later load first.
        self._queue: deque[_Done | _PendingLoad] = deque()
        self._loads: dict[int, _PendingLoad] = {}
        self._num_gpu_blocks = int(storage.config.num_blocks)

        # The pool lives in the shared region so the disk tier reads the same
        # bytes. Each page takes its slice of every row, in page order.
        self._host: list[np.ndarray] = []
        for page in storage.pages:
            page_bytes = int(page.shape[1])
            view = region.create_next_worker_view(page_bytes * blocks_per_chunk)
            host = (
                view.numpy()
                .view(np.uint8)
                .reshape(num_cpu_chunks, blocks_per_chunk, page_bytes)
            )
            # A silent numpy copy would hide stores from the disk tier.
            if host.ctypes.data != view.data_ptr():
                raise RuntimeError("host pool view is not zero-copy")
            self._host.append(host)
        block_bytes = sum(host.shape[2] for host in self._host)
        self._blocks_per_slice = max(1, _SLICE_BYTES // max(block_bytes, 1))

        # The spec rounds each chunk up to BLOCK_SIZE_ALIGNMENT. Anything
        # beyond that padding means the two sides disagree on the layout.
        carved = block_bytes * blocks_per_chunk
        padding = kv_bytes_per_chunk - carved
        if not 0 <= padding < MetalSharedOffloadRegion.BLOCK_SIZE_ALIGNMENT:
            raise ValueError(
                f"host pool carves {carved} bytes per chunk but the spec sized "
                f"{kv_bytes_per_chunk}"
            )
        logger.info(
            "KV offloading host pool: %.1f MB (%d chunks x %d blocks, %d pages)",
            carved * num_cpu_chunks / 1e6,
            num_cpu_chunks,
            blocks_per_chunk,
            len(self._host),
        )

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        if not isinstance(device_ptrs, DevicePointers) or not isinstance(
            dst_spec, CPULoadStoreSpec
        ):
            raise ValueError(
                f"unexpected store spec types {type(device_ptrs).__name__} -> "
                f"{type(dst_spec).__name__}"
            )
        self._submit_store(job_id, device_ptrs, dst_spec)
        return True

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        if not isinstance(src_spec, CPULoadStoreSpec) or not isinstance(
            device_ptrs, DevicePointers
        ):
            raise ValueError(
                f"unexpected load spec types {type(src_spec).__name__} -> "
                f"{type(device_ptrs).__name__}"
            )
        # Scheduled on the default stream and not waited on here. An expedited
        # load is not parked behind other loads; the caller waits before the
        # same step's forward. Earlier slices of this load are waited on only
        # to keep a single slice of source rows alive.
        self._submit_load(job_id, device_ptrs, src_spec)
        return True

    def _finish_now(self, job_id: int, num_bytes: int, started: float) -> None:
        self._queue.append(
            _Done(
                TransferResult(
                    job_id=job_id,
                    success=True,
                    transfer_size=num_bytes,
                    transfer_time=time.perf_counter() - started,
                )
            )
        )

    def _submit_store(
        self,
        job_id: int,
        device_ptrs: DevicePointers,
        cpu_spec: CPULoadStoreSpec,
    ) -> None:
        start = time.perf_counter()
        num_bytes = 0
        for gpu_ids, chunks, subs in self._slices(device_ptrs, cpu_spec, store=True):
            num_bytes += self._store(gpu_ids, chunks, subs)
        self._finish_now(job_id, num_bytes, start)

    def _submit_load(
        self,
        job_id: int,
        device_ptrs: DevicePointers,
        cpu_spec: CPULoadStoreSpec,
    ) -> None:
        started = time.perf_counter()
        in_flight: _ScheduledSlice | None = None
        total = 0
        for gpu_ids, chunks, subs in self._slices(device_ptrs, cpu_spec, store=False):
            if in_flight is not None:
                # The next slice's rows would otherwise stack on this one.
                _await_load_fences(in_flight.fences)
                in_flight.release()
            in_flight = self._schedule_load(gpu_ids, chunks, subs)
            total += in_flight.num_bytes
        if in_flight is None:
            self._finish_now(job_id, 0, started)
            return
        job = _PendingLoad(
            job_id=job_id,
            rows=in_flight.rows,
            fences=in_flight.fences,
            num_bytes=total,
            started=started,
        )
        self._loads[job_id] = job
        self._queue.append(job)
        self._arm_load(job)

    def _arm_load(self, job: _PendingLoad) -> None:
        """Wait for the tail slice off the submitter so submit can return."""

        def finish() -> None:
            try:
                _await_load_fences(job.fences)
                job.success = True
            except Exception:
                logger.exception("KV offload load job %s failed", job.job_id)
                job.success = False
            finally:
                job.finished_at = time.perf_counter()
                # The kernel has finished reading these, or it failed.
                job.rows.clear()
                job.fences.clear()
                job.ready.set()

        threading.Thread(
            target=finish,
            name=f"metal-kv-load-{job.job_id}",
            daemon=True,
        ).start()

    def _slices(self, device_ptrs: DevicePointers, cpu_spec, *, store: bool):
        """Validate a transfer and yield it in slices of (gpu, chunk, sub-slot).

        The first chunk may be entered mid-chunk: ``block_indices[0] %
        blocks_per_chunk`` sub-slots are skipped, as in upstream's CUDA worker.
        """
        # Raise, not assert: bad ids corrupt silently and must fail under -O.
        if self.region is None:
            raise RuntimeError("KV offloading worker is shut down")
        group_sizes = device_ptrs.group_block_counts
        ref_counts = tuple(map(len, self.kv_caches.group_data_refs))
        if (
            len(group_sizes) != len(ref_counts)
            or device_ptrs.group_data_ref_counts != ref_counts
        ):
            raise ValueError(
                "device pointers do not match the registered cache group counts"
            )
        if len(device_ptrs.block_indices) != len(group_sizes):
            raise ValueError(
                f"block_indices must have one entry per KV cache group, got "
                f"{device_ptrs.block_indices!r} for {group_sizes!r}"
            )
        if any(index < 0 for index in device_ptrs.block_indices):
            raise ValueError("block indices must be non-negative")
        cpu_ids = cpu_spec.block_ids
        if len(cpu_ids) and (
            int(cpu_ids.min()) < 0 or int(cpu_ids.max()) >= self.num_cpu_chunks
        ):
            raise ValueError(
                f"CPU chunk ids out of range [{int(cpu_ids.min())}, "
                f"{int(cpu_ids.max())}] for {self.num_cpu_chunks} chunks"
            )

        # The groups share the allocator's physical block IDs. Map each group's
        # pointers and chunk span before gathering/scattering them in one pass.
        all_ids, all_chunks, all_subs = [], [], []
        cpu_offset = 0
        factor = self.blocks_per_chunk
        for group in iter_pointer_groups(device_ptrs, factor):
            cpu_end = cpu_offset + group.n_chunks
            if cpu_end > len(cpu_ids):
                raise ValueError("CPU chunks too few for the cache groups")
            lo = group.dev_ptr_offset
            all_ids.append(
                self._block_ids(
                    device_ptrs.ptrs[lo : lo + group.group_size], group.group_idx
                )
            )
            chunk_indices, sub_slots = np.divmod(
                np.arange(group.group_size) + group.skip, factor
            )
            all_chunks.append(cpu_ids[cpu_offset + chunk_indices])
            all_subs.append(sub_slots)
            cpu_offset = cpu_end
        if cpu_offset != len(cpu_ids):
            raise ValueError("extra CPU chunks for the cache groups")
        if not all_ids:
            return
        gpu_ids = np.concatenate(all_ids)
        if int(gpu_ids.min()) < 0 or int(gpu_ids.max()) >= self._num_gpu_blocks:
            raise ValueError(
                f"GPU block ids out of range [{int(gpu_ids.min())}, "
                f"{int(gpu_ids.max())}] for {self._num_gpu_blocks} blocks"
            )
        # The scatter writes destinations in parallel; repeats would race.
        if not store and len(np.unique(gpu_ids)) != len(gpu_ids):
            raise ValueError("duplicate GPU block ids in a load")
        chunks = np.concatenate(all_chunks)
        subs = np.concatenate(all_subs)
        step = self._blocks_per_slice
        for lo in range(0, len(gpu_ids), step):
            yield gpu_ids[lo : lo + step], chunks[lo : lo + step], subs[lo : lo + step]

    def _block_ids(self, ptrs: np.ndarray, group_index: int) -> np.ndarray:
        """Invert ``resolve_device_pointers`` for the group's first data ref.

        Every data ref of a group addresses the same blocks, and the copies
        move every page, so one ref is enough.
        """
        ref = self.kv_caches.group_data_refs[group_index][0]
        tensor = self.kv_caches.tensors[ref.tensor_idx].tensor
        # A pointer below the base wraps outside the range _slices accepts.
        offsets = ptrs - np.uint64(tensor.data_ptr())
        return (offsets // np.uint64(tensor.stride(0))).astype(np.int64)

    def _store(self, gpu_ids, chunks, subs) -> int:
        src = mx.array(gpu_ids, dtype=mx.int32)
        rows = [page[src] for page in self.storage.pages]
        mx.eval(*rows)
        moved = 0
        for host, page_rows in zip(self._host, rows, strict=True):
            data = np.frombuffer(memoryview(page_rows), dtype=np.uint8)
            host[chunks, subs] = data.reshape(page_rows.shape)
            moved += data.nbytes
        return moved

    def _schedule_load(self, gpu_ids, chunks, subs) -> _ScheduledSlice:
        """Scatter host rows into the pages and commit that work.

        The scatter reads the current page view, so it is ordered after any
        pending native write to these blocks, including stale zeroing. The
        returned rows and fences stay referenced by the in-flight load until
        the commit has signaled.
        """
        moved = 0
        rows: list[mx.array] = []
        for host in self._host:
            # Fancy indexing copies, so the pool row may be reused once this
            # returns. The array built from that copy is what the kernel reads.
            host_rows = host[chunks, subs]
            rows.append(mx.array(host_rows))
            moved += host_rows.nbytes
        self.storage.scatter_rows(rows, gpu_ids)
        # Page assignment already chained mx.depends onto these buffers.
        # Snapshot this generation; later steps replace storage.buffers.
        fences = list(self.storage.buffers)
        if fences:
            mx.async_eval(*fences)
        return _ScheduledSlice(rows=rows, fences=fences, num_bytes=moved)

    def get_finished(self) -> list[TransferResult]:
        finished: list[TransferResult] = []
        kept: deque[_Done | _PendingLoad] = deque()
        load_blocked = False
        for item in self._queue:
            if isinstance(item, _PendingLoad):
                if load_blocked or not item.ready.is_set():
                    load_blocked = True
                    kept.append(item)
                    continue
                self._loads.pop(item.job_id, None)
                finished.append(item.to_result())
                continue
            finished.append(item.result)
        self._queue = kept
        return finished

    def wait(self, job_ids: set[int]) -> None:
        """Block until these loads have signaled.

        The connector calls this for expedited loads before the same step's
        forward. A job that already finished, or was never submitted, is not
        an error.
        """
        for job_id in job_ids:
            job = self._loads.get(job_id)
            if job is not None:
                job.ready.wait()

    def release_host_pool(self) -> None:
        if self.region is not None:
            self.region.release_pages()

    def restore_host_pool(self) -> None:
        if self.region is not None:
            self.region.reuse_pages()

    def shutdown(self) -> None:
        # The tail slice's kernel may still be reading its source rows.
        for job in list(self._loads.values()):
            job.ready.wait()
        self._loads.clear()
        self._queue.clear()
        self._host.clear()
        if self.region is not None:
            self.region.cleanup()
            self.region = None
