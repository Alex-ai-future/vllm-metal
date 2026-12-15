# SPDX-License-Identifier: Apache-2.0
"""OffloadingWorker moving KV chunks between ``KVCacheStorage`` and the host pool.

Upstream resolves blocks to device pointers; the worker turns those back into
block ids and moves whole pages of ``storage.pages``, the regions of vLLM's KV
allocation, through MLX. Loads write with the native scatter, as
``KVCacheStorage.copy_blocks`` does: an MLX index-assign on a page view never
reaches the buffer.

``submit_store`` and ``submit_load`` append the job's slice addresses and
return. Each direction has one background thread and one stream that thread
alone encodes. The thread copies a single slice of at most 256 MiB, waits
for that slice's fence, drops the slice, and only then starts the next. A
store then writes the gathered rows into the host pool; the job becomes
ready only after that write, which is what the disk tier reads. A load
scatters onto the cache and becomes ready after its last slice.

``wait`` blocks until those jobs are ready. The connector calls it for the
sync loads this step's forward will read. ``make_compute_wait`` is the store
fence: for the newest flushed store it publishes the last slice's gather as
a dependency of the cache buffers, so this step's writes of those blocks
run after the gather. The forward thread waits only until that last slice
has been queued.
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


def _await_fences(fences: list[mx.array]) -> None:
    """Block until these scheduled arrays are available.

    ``mx.async_eval`` has already committed them. ``mx.eval`` on an array that
    is no longer unscheduled only waits for its event.
    """
    if fences:
        mx.eval(*fences)


def _await_load_fences(fences: list[mx.array]) -> None:
    """Load-thread fence wait. Tests stall this without stalling stores."""
    _await_fences(fences)


def _await_store_fences(fences: list[mx.array]) -> None:
    """Store-thread fence wait. Tests stall this without stalling loads."""
    _await_fences(fences)


@dataclass
class _Done:
    result: TransferResult


@dataclass
class _PendingLoad:
    """One load queued for the background thread.

    ``slices`` are numpy index triples, not GPU arrays. ``rows`` are the
    ``mx.array`` buffers the scatter kernel reads for the slice in flight.
    Fancy indexing has already copied those host-pool rows, so the pool may
    be reused; the arrays stay until that slice's fence has been awaited.
    ``ready`` is set only after the last slice's fence.
    """

    job_id: int
    slices: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    started: float
    rows: list[mx.array] = field(default_factory=list)
    num_bytes: int = 0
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
class _PendingStore:
    """One store queued for the background thread.

    ``slices`` are numpy index triples. ``fences`` are the last slice's
    gather outputs, published before that slice is awaited so
    ``make_compute_wait`` can order a later write behind the gather while
    the copy is still in flight. ``ready`` is set only after the gathered
    rows have been written into the host pool.
    """

    job_id: int
    slices: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    started: float
    fences: list[mx.array] = field(default_factory=list)
    num_bytes: int = 0
    gather_ready: threading.Event = field(default_factory=threading.Event)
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
        # Submission order. A load stays until its fence has signaled, a
        # store until its host-pool write has. ``get_finished`` may emit a
        # later store while an earlier load is still open, and the reverse,
        # and it will not emit a later job of the same direction first.
        self._queue: deque[_Done | _PendingLoad | _PendingStore] = deque()
        self._loads: dict[int, _PendingLoad] = {}
        self._stores: dict[int, _PendingStore] = {}
        # Jobs the background threads have not started. Append and pop share
        # ``_cv``. Neither thread exits after one pass.
        self._incoming_loads: list[_PendingLoad] = []
        self._incoming_stores: list[_PendingStore] = []
        self._cv = threading.Condition()
        self._stop = False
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
        # Each stream is encoded only by its loop. Forward stays on this
        # thread's default stream. new_thread_unsafe_stream is visible from
        # the worker thread; its encoder must not be encoded from two
        # threads at once.
        self._load_stream = mx.new_thread_unsafe_stream(mx.gpu)
        self._store_stream = mx.new_thread_unsafe_stream(mx.gpu)
        self._loader = threading.Thread(
            target=self._load_loop,
            name="metal-kv-load",
            daemon=True,
        )
        self._storer = threading.Thread(
            target=self._store_loop,
            name="metal-kv-store",
            daemon=True,
        )
        self._loader.start()
        self._storer.start()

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
        # Queued for the store thread. The caller fences flushed jobs with
        # make_compute_wait before this step's forward writes their blocks.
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
        # Queued for the load thread. expedited marks the connector's sync
        # load and does not change this method. The caller waits on those
        # job ids before the same step's forward.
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
        # Validates and keeps numpy indexes only. The gather is the store
        # thread's work, one slice at a time.
        slices = list(self._slices(device_ptrs, cpu_spec, store=True))
        if not slices:
            self._finish_now(job_id, 0, time.perf_counter())
            return
        # Commit writes already sitting on this thread's stream. The store
        # thread can then read their events. It cannot encode this thread's
        # stream, and this does not wait for the GPU.
        if self.storage.buffers:
            mx.async_eval(*self.storage.buffers)
        job = _PendingStore(
            job_id=job_id,
            slices=slices,
            started=time.perf_counter(),
        )
        with self._cv:
            self._stores[job_id] = job
            self._queue.append(job)
            self._incoming_stores.append(job)
            self._cv.notify_all()

    def _submit_load(
        self,
        job_id: int,
        device_ptrs: DevicePointers,
        cpu_spec: CPULoadStoreSpec,
    ) -> None:
        # Validates and keeps numpy indexes only. The host-row copy is the
        # load thread's work, one slice at a time.
        slices = list(self._slices(device_ptrs, cpu_spec, store=False))
        if not slices:
            self._finish_now(job_id, 0, time.perf_counter())
            return
        # Commit writes already sitting on this thread's stream (a lazy
        # zero of these blocks). The load thread can then wait on their
        # events. It cannot encode this thread's stream, and this does not
        # wait for the GPU.
        if self.storage.buffers:
            mx.async_eval(*self.storage.buffers)
        job = _PendingLoad(
            job_id=job_id,
            slices=slices,
            started=time.perf_counter(),
        )
        with self._cv:
            self._loads[job_id] = job
            self._queue.append(job)
            self._incoming_loads.append(job)
            self._cv.notify_all()

    def _load_loop(self) -> None:
        """Run queued loads, one slice of source rows at a time.

        Sets this thread's default stream to ``_load_stream`` so the views
        and copies built here are encodable here. The forward thread never
        encodes that stream.
        """
        mx.set_default_stream(self._load_stream)
        while True:
            with self._cv:
                while not self._incoming_loads and not self._stop:
                    self._cv.wait()
                if not self._incoming_loads:
                    return
                job = self._incoming_loads.pop(0)
            self._run_load(job)

    def _store_loop(self) -> None:
        """Run queued stores, one slice of gathered rows at a time.

        Sets this thread's default stream to ``_store_stream`` so the gathers
        built here are encodable here. The forward thread never encodes that
        stream.
        """
        mx.set_default_stream(self._store_stream)
        while True:
            with self._cv:
                while not self._incoming_stores and not self._stop:
                    self._cv.wait()
                if not self._incoming_stores:
                    return
                job = self._incoming_stores.pop(0)
            self._run_store(job)

    def _run_load(self, job: _PendingLoad) -> None:
        try:
            total = 0
            for gpu_ids, chunks, subs in job.slices:
                scheduled = self._schedule_load(gpu_ids, chunks, subs)
                total += scheduled.num_bytes
                job.rows = scheduled.rows
                _await_load_fences(scheduled.fences)
                job.rows = []
                scheduled.release()
            job.num_bytes = total
            job.success = True
        except Exception:
            logger.exception("KV offload load job %s failed", job.job_id)
            job.success = False
        finally:
            job.finished_at = time.perf_counter()
            job.rows.clear()
            job.ready.set()

    def _run_store(self, job: _PendingStore) -> None:
        try:
            total = 0
            last = len(job.slices) - 1
            for index, (gpu_ids, chunks, subs) in enumerate(job.slices):
                scheduled = self._schedule_store(gpu_ids)
                total += scheduled.num_bytes
                if index == last:
                    # Published before the wait, so make_compute_wait can
                    # fence this gather while it is still in flight. Earlier
                    # slices have already been awaited.
                    job.fences = list(scheduled.fences)
                    job.gather_ready.set()
                _await_store_fences(scheduled.fences)
                self._write_host(scheduled.rows, chunks, subs)
                scheduled.release()
            job.num_bytes = total
            job.success = True
        except Exception:
            logger.exception("KV offload store job %s failed", job.job_id)
            job.success = False
        finally:
            job.fences = []
            job.gather_ready.set()
            job.finished_at = time.perf_counter()
            job.ready.set()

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

    def _schedule_store(self, gpu_ids) -> _ScheduledSlice:
        """Gather one slice on ``_store_stream`` and commit it.

        The buffer lock covers the read and the commit, so a forward write
        cannot publish an unscheduled node this thread would then have to
        encode. The gather outputs are the fence.
        """
        with self.storage.buffer_lock:
            src = mx.array(gpu_ids, dtype=mx.int32)
            rows = [page[src] for page in self.storage.pages]
            if rows:
                mx.async_eval(*rows)
        moved = sum(int(row.nbytes) for row in rows)
        return _ScheduledSlice(rows=rows, fences=rows, num_bytes=moved)

    def _write_host(self, rows: list[mx.array], chunks, subs) -> None:
        """Copy gathered rows into the host pool. The rows are already evaluated."""
        for host, page_rows in zip(self._host, rows, strict=True):
            data = np.frombuffer(memoryview(page_rows), dtype=np.uint8)
            host[chunks, subs] = data.reshape(page_rows.shape)

    def _schedule_load(self, gpu_ids, chunks, subs) -> _ScheduledSlice:
        """Copy one slice, scatter it on ``_load_stream``, and publish it.

        The buffer lock is held across the scatter and the commit, so a
        forward write cannot rebind ``storage.buffers`` onto an unscheduled
        node this thread would then have to encode. The scatter outputs are
        committed before they are published, and they are what the fence
        waits on: a later ``mx.depends`` on this same stream would not.
        """
        from vllm_metal.metal import get_ops

        # Held across the copy and the commit. A zero or forward write blocks
        # in ``CacheViews.__setitem__`` instead of publishing an unscheduled
        # node on the forward stream, which this thread cannot encode.
        with self.storage.buffer_lock:
            moved = 0
            rows: list[mx.array] = []
            for host in self._host:
                # Fancy indexing copies, so the pool row may be reused once
                # this returns. The array built from that copy is what the
                # kernel reads.
                host_rows = host[chunks, subs]
                rows.append(mx.array(host_rows))
                moved += int(host_rows.nbytes)
            dst = mx.array(gpu_ids, dtype=mx.int32)
            written = [
                get_ops().gdn_state_scatter(
                    self.storage.pages[i],
                    page_rows,
                    dst,
                    stream=self._load_stream,
                )
                for i, page_rows in enumerate(rows)
            ]
            if written:
                mx.async_eval(*written)
            for index, value in enumerate(written):
                region = self.storage.pages.descriptors[index][0]
                self.storage.buffers[region] = value
        return _ScheduledSlice(rows=rows, fences=written, num_bytes=moved)

    def get_finished(self) -> list[TransferResult]:
        finished: list[TransferResult] = []
        kept: deque[_Done | _PendingLoad | _PendingStore] = deque()
        load_blocked = False
        store_blocked = False
        for item in self._queue:
            if isinstance(item, _PendingLoad):
                if load_blocked or not item.ready.is_set():
                    load_blocked = True
                    kept.append(item)
                    continue
                self._loads.pop(item.job_id, None)
                finished.append(item.to_result())
                continue
            if isinstance(item, _PendingStore):
                if store_blocked or not item.ready.is_set():
                    store_blocked = True
                    kept.append(item)
                    continue
                self._stores.pop(item.job_id, None)
                finished.append(item.to_result())
                continue
            if store_blocked:
                kept.append(item)
                continue
            finished.append(item.result)
        self._queue = kept
        return finished

    def wait(self, job_ids: set[int]) -> None:
        """Block until these jobs have signaled.

        The connector calls this for sync loads before the same step's
        forward, and it waits until ``ready``: the load's last slice, or the
        store's host-pool write, not a poll. A job that already finished, or
        was never submitted, is not an error.
        """
        for job_id in job_ids:
            load = self._loads.get(job_id)
            if load is not None:
                load.ready.wait()
            store = self._stores.get(job_id)
            if store is not None:
                store.ready.wait()

    def make_compute_wait(self, job_ids: set[int]) -> None:
        """Order this step's cache writes after the newest flushed store.

        Stores run in submission order on one stream, and each slice is
        queued only after the previous fence, so the newest flushed job's
        last gather implies the earlier ones. This waits until that gather
        exists, then makes the cache buffers depend on it. The GPU runs the
        gather before a later write; this thread does not wait for the copy.
        A job that already finished, or was never a store, is not an error.
        """
        chosen: _PendingStore | None = None
        for item in reversed(self._queue):
            if isinstance(item, _PendingStore) and item.job_id in job_ids:
                chosen = item
                break
        if chosen is None:
            return
        chosen.gather_ready.wait()
        fences = list(chosen.fences)
        if chosen.ready.is_set() or not fences:
            return
        # The commit stays under the lock. The store thread reads these
        # buffers; an unscheduled depends node is not encodable there.
        with self.storage.buffer_lock:
            self.storage.buffers = mx.depends(self.storage.buffers, fences)
            if self.storage.buffers:
                mx.async_eval(*self.storage.buffers)

    def release_host_pool(self) -> None:
        # The pool is the store destination and the load source. Sleep can
        # free it only after those copies have finished with it.
        for job in list(self._stores.values()):
            job.ready.wait()
        for job in list(self._loads.values()):
            job.ready.wait()
        if self.region is not None:
            self.region.release_pages()

    def restore_host_pool(self) -> None:
        if self.region is not None:
            self.region.reuse_pages()

    def shutdown(self) -> None:
        # The slices in flight may still be reading their source rows.
        for job in list(self._loads.values()):
            job.ready.wait()
        for job in list(self._stores.values()):
            job.ready.wait()
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._loader.join()
        self._storer.join()
        self._loads.clear()
        self._stores.clear()
        self._queue.clear()
        self._incoming_loads.clear()
        self._incoming_stores.clear()
        self._host.clear()
        if self.region is not None:
            self.region.cleanup()
            self.region = None
