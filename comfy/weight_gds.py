import ctypes
import logging
import os
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import torch

from comfy.cli_args import args


_reader = ContextVar("gds_weight_reader", default=None)


def current_reader():
    return _reader.get()


def _library_path(library):
    if library is not None:
        return Path(library).resolve()
    return Path(__file__).with_name("libcomfy_weight_gds.so")


def check_paths(weight_file, library, double_buffer, block_prefetch_mib=0, *, role="DiT"):
    if not Path(weight_file).is_file():
        raise SystemExit(f"GDS weight file does not exist: {weight_file}")
    library = _library_path(library)
    if not library.is_file():
        raise SystemExit(f"GDS library does not exist: {library}. Build it with comfy/build_weight_gds.sh.")
    try:
        lib = _load_library(library)
        if block_prefetch_mib:
            _bind_prefetch(lib, library)
    except (OSError, RuntimeError) as e:
        raise SystemExit(str(e)) from e
    logging.info("GDS enabled for %s, double_buffer=%s (CUDA graphs disabled)",
                 os.path.realpath(weight_file), double_buffer)
    if block_prefetch_mib:
        logging.info("GDS %s block lookahead enabled with a %d MiB GPU buffer, threads=%d io_mib=%d",
                     role, block_prefetch_mib, args.gds_prefetch_threads, args.gds_prefetch_io_mib)


class _ReadCounts(ctypes.Structure):
    _fields_ = [("cufile_reads", ctypes.c_uint64), ("cufile_bytes", ctypes.c_uint64),
                ("eof_host_bytes", ctypes.c_uint64), ("cuda_waits", ctypes.c_uint64),
                ("cufile_seconds", ctypes.c_double), ("d2d_cuda_seconds", ctypes.c_double),
                ("cuda_wait_seconds", ctypes.c_double)]


class _PrefetchRange(ctypes.Structure):
    _fields_ = [("file_offset", ctypes.c_int64), ("bytes", ctypes.c_size_t), ("buffer_offset", ctypes.c_size_t)]


def _bind_prefetch(lib, library):
    # Optional symbols extend ABI 2 without changing its existing entry points.
    try:
        allocate = lib.comfy_gds_allocate_prefetch
        prefetch = lib.comfy_gds_prefetch
        copy = lib.comfy_gds_copy_prefetched
        release = lib.comfy_gds_release_prefetch
    except AttributeError as e:
        raise RuntimeError(f"GDS library has no block prefetch support: {library}. Rebuild it with comfy/build_weight_gds.sh.") from e
    allocate.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    allocate.restype = ctypes.c_int
    prefetch.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PrefetchRange), ctypes.c_size_t,
                         ctypes.POINTER(_ReadCounts), ctypes.c_char_p, ctypes.c_size_t]
    prefetch.restype = ctypes.c_int
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    copy.restype = ctypes.c_int
    release.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    release.restype = ctypes.c_int
    if (args.gds_prefetch_threads, args.gds_prefetch_io_mib) != (1, 16):
        try:
            configure = lib.comfy_gds_configure_prefetch
        except AttributeError as e:
            raise RuntimeError(f"GDS library lacks configurable prefetch: {library}. Rebuild it with comfy/build_weight_gds.sh.") from e
        configure.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        configure.restype = ctypes.c_int
        return configure
    return None


def _plan_prefetch(slices, capacity, file_size):
    ranges = []
    offsets = {}
    alignment = 4096
    aligned_end = file_size // alignment * alignment
    used = 0
    for info in sorted(slices, key=lambda info: (info.offset, info.size)):
        key = info.offset, info.size
        if key in offsets or info.offset < 0 or info.size <= 0 or info.offset + info.size > aligned_end:
            continue
        start = info.offset // alignment * alignment
        end = (info.offset + info.size + alignment - 1) // alignment * alignment
        if ranges and start <= ranges[-1].file_offset + ranges[-1].bytes:
            last = ranges[-1]
            extra = max(0, end - last.file_offset - last.bytes)
            if used + extra > capacity:
                continue
            offsets[key] = last.buffer_offset + info.offset - last.file_offset
            last.bytes += extra
        else:
            extra = end - start
            if used + extra > capacity:
                continue
            ranges.append(_PrefetchRange(start, extra, used))
            offsets[key] = used + info.offset - start
        used += extra
    return (_PrefetchRange * len(ranges))(*ranges), offsets


def _segment_prefetch_ranges(ranges, buffer_start, capacity, segment_bytes):
    segments = {}
    for read_range in ranges:
        file_offset = read_range.file_offset
        buffer_offset = (buffer_start + read_range.buffer_offset) % capacity
        remaining = read_range.bytes
        while remaining:
            segment = buffer_offset // segment_bytes
            end = min(capacity, (segment + 1) * segment_bytes)
            size = min(remaining, end - buffer_offset)
            segments.setdefault(segment, []).append(_PrefetchRange(file_offset, size, buffer_offset))
            file_offset += size
            buffer_offset = (buffer_offset + size) % capacity
            remaining -= size
    return segments


class _BlockPrefetch:
    def __init__(self, reader, capacity, segment_bytes=0):
        self.reader = reader
        self.capacity = capacity
        self.segment_bytes = min(segment_bytes, capacity)
        self.threads = args.gds_prefetch_threads
        self.io_mib = args.gds_prefetch_io_mib
        self.executor = None
        self.disabled = False
        self.allocated = False
        self.job = None
        self.block = None
        self.offsets = {}
        self.consuming = False
        self.copy_streams = set()
        self.reuse_events = []
        self.segment_jobs = {}
        self.segment_reuse_events = {}
        self.block_buffer_start = 0
        self.next_buffer_start = 0
        self.counts = _ReadCounts()
        self.blocks_queued = 0
        self.segments_queued = 0
        self.tensors_used = 0
        self.bytes_used = 0
        self.consumer_wait_seconds = 0.0
        self.buffer_wait_seconds = 0.0
        self.read_wall_seconds = 0.0
        self.block_payload = 0
        self.block0_calls = 0
        self.block0_full_hits = 0
        self.block0_payload = 0
        self.block0_repeat_payload = 0
        self.cast_blocks = 0
        self.cast_fits = 0
        self.cast_peak = 0

    def record_cast(self, size, previous):
        self.cast_blocks += 1
        self.cast_fits += int(size <= previous)
        self.cast_peak = max(self.cast_peak, size)

    def record_block(self, first, full_hit, payload):
        # Consumer payload includes copies from lookahead. Worker reads and
        # cuFile alignment padding are counted separately by the native reader.
        self.block_payload += payload
        if first:
            if self.block0_calls:
                self.block0_repeat_payload += payload
            self.block0_calls += 1
            self.block0_full_hits += int(full_hit)
            self.block0_payload += payload

    def available(self):
        if self.disabled:
            return False
        if self.segment_jobs:
            if any(not job.done() for job in self.segment_jobs.values()):
                return False
            for job in self.segment_jobs.values():
                job.result()
            self.segment_jobs.clear()
        if self.job is not None:
            if not self.job.done():
                return False
            self.job.result()
            self.job = None
        return True

    def schedule(self, block, slices, device):
        reader = self.reader
        fd = reader.source_fd(slices[0])
        ranges, offsets = _plan_prefetch(slices, self.capacity, reader.file_stat.st_size)
        if not ranges:
            return
        if not self.allocated:
            with torch.cuda.device(device):
                reader.ensure_open(fd, device)
                configure = _bind_prefetch(reader.lib, reader.library)
                status = reader.lib.comfy_gds_allocate_prefetch(reader.handle, self.capacity, reader.error, len(reader.error))
            if status < 0:
                raise RuntimeError(f"GDS {reader.role} block buffer setup failed: {reader.error.value.decode(errors='replace')}")
            if status > 0:
                self.disabled = True
                logging.warning("GDS %d MiB %s block buffer unavailable, using demand reads: %s",
                                self.capacity >> 20, reader.role, reader.error.value.decode(errors="replace"))
                return
            self.allocated = True
            if configure is not None:
                with torch.cuda.device(device):
                    status = configure(reader.handle, self.threads, min(self.io_mib << 20, self.capacity),
                                       reader.error, len(reader.error))
                if status:
                    raise RuntimeError(f"GDS {reader.role} prefetch setup failed: {reader.error.value.decode(errors='replace')}")
            if self.executor is None:
                # Serialize buffer reuse. The native reader parallelizes each submission.
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gds-" + reader.role.lower())
        elif device != reader.device:
            raise RuntimeError("GDS block prefetch requires one CUDA device per prompt.")
        if self.segment_bytes:
            self._schedule_segments(ranges)
        else:
            self.job = self.executor.submit(self._read_block, ranges, self.reuse_events)
            self.reuse_events = []
        self.block = block
        self.offsets = offsets
        self.blocks_queued += 1

    def _schedule_segments(self, ranges):
        self.block_buffer_start = self.next_buffer_start
        segments = _segment_prefetch_ranges(ranges, self.block_buffer_start, self.capacity, self.segment_bytes)
        for segment, reads in segments.items():
            events = tuple(self.segment_reuse_events.get(segment, {}).values())
            batch = (_PrefetchRange * len(reads))(*reads)
            self.segment_jobs[segment] = self.executor.submit(self._read_block, batch, events)
            self.segment_reuse_events.pop(segment, None)
        self.segments_queued += len(segments)

        # Start the next read after this block so it can use the untouched space first.
        used = ranges[-1].buffer_offset + ranges[-1].bytes
        end = (self.block_buffer_start + used) % self.capacity
        self.next_buffer_start = ((end + self.segment_bytes - 1) // self.segment_bytes) * self.segment_bytes
        if self.next_buffer_start >= self.capacity:
            self.next_buffer_start = 0

    def _wait_segments(self):
        if self.segment_jobs:
            jobs = self.segment_jobs.values()
            wait(jobs)
            for job in jobs:
                job.result()

    def _read_block(self, ranges, events):
        reader = self.reader
        error = ctypes.create_string_buffer(512)
        with torch.cuda.device(reader.device):
            start = perf_counter()
            for event in events:
                event.synchronize()
            self.buffer_wait_seconds += perf_counter() - start
            # Exclude CUDA reuse waits. cuFile call durations can overlap across threads.
            start = perf_counter()
            status = reader.lib.comfy_gds_prefetch(reader.handle, ranges, len(ranges), ctypes.byref(self.counts), error, len(error))
            self.read_wall_seconds += perf_counter() - start
        if status:
            raise RuntimeError(f"GDS {reader.role} block prefetch failed for {reader.path}: {error.value.decode(errors='replace')}")

    @contextmanager
    def consume(self, block):
        if self.block is not block:
            yield
            return
        self.consuming = True
        previous_hits = self.tensors_used
        try:
            yield
            if self.segment_jobs and self.tensors_used > previous_hits:
                # A slice can become resident after planning. Drain unused reads after
                # enqueueing the D2D copies so they do not displace the next prefetch.
                start = perf_counter()
                self._wait_segments()
                self.consumer_wait_seconds += perf_counter() - start
        finally:
            self.consuming = False
            self.block = None
            self.offsets.clear()
            if not self.segment_bytes:
                for stream in self.copy_streams:
                    event = torch.cuda.Event(blocking=True)
                    event.record(stream)
                    self.reuse_events.append(event)
                self.copy_streams.clear()

    def copy(self, info, destination, stream):
        if not self.consuming:
            return False
        offset = self.offsets.get((info.offset, info.size))
        if offset is None:
            return False
        if self.segment_bytes:
            self._copy_from_segments(info, offset, destination.data_ptr(), stream)
        else:
            if self.job is not None:
                start = perf_counter()
                self.job.result()
                self.consumer_wait_seconds += perf_counter() - start
                self.job = None
            self.copy_streams.add(stream)
            self._copy_prefetched(info, offset, info.size, destination.data_ptr(), stream)
        self.tensors_used += 1
        self.bytes_used += info.size
        return True

    def _copy_from_segments(self, info, offset, address, stream):
        offset = (self.block_buffer_start + offset) % self.capacity
        first_size = min(info.size, self.capacity - offset)
        copies = [(offset, first_size, address)]
        if first_size < info.size:
            copies.append((0, info.size - first_size, address + first_size))

        segments = set()
        for copy_offset, size, _ in copies:
            segments.update(range(copy_offset // self.segment_bytes, (copy_offset + size - 1) // self.segment_bytes + 1))
        wait_start = perf_counter()
        for segment in segments:
            self.segment_jobs[segment].result()
        self.consumer_wait_seconds += perf_counter() - wait_start

        self.copy_streams.add(stream)
        for copy_offset, size, target in copies:
            self._copy_prefetched(info, copy_offset, size, target, stream)
        event = torch.cuda.Event(blocking=True)
        event.record(stream)
        for segment in segments:
            # The latest event on each stream also covers its earlier copies.
            self.segment_reuse_events.setdefault(segment, {})[stream] = event
        self.copy_streams.discard(stream)

    def _copy_prefetched(self, info, offset, size, address, stream):
        reader = self.reader
        status = reader.lib.comfy_gds_copy_prefetched(reader.handle, offset, size, address,
                                                     stream.cuda_stream, reader.error, len(reader.error))
        if status:
            raise RuntimeError(f"GDS {reader.role} block copy failed at offset {info.offset}: {reader.error.value.decode(errors='replace')}")

    def finish(self, release_buffer):
        job, self.job = self.job, None
        reader = self.reader
        try:
            if job is not None:
                job.result()
            self._wait_segments()
        finally:
            # Any use of the block buffer recorded before teardown must outlive its copies.
            with torch.cuda.device(reader.device):
                for stream in self.copy_streams:
                    stream.synchronize()
                for event in self.reuse_events:
                    event.synchronize()
                for events in self.segment_reuse_events.values():
                    for event in events.values():
                        event.synchronize()
                if release_buffer and self.allocated:
                    status = reader.lib.comfy_gds_release_prefetch(reader.handle, reader.error, len(reader.error))
                    if status:
                        raise RuntimeError(f"GDS {reader.role} block buffer cleanup failed: {reader.error.value.decode(errors='replace')}")
                    self.allocated = False
            self.copy_streams.clear()
            self.reuse_events.clear()
            self.segment_jobs.clear()
            self.segment_reuse_events.clear()
            self.next_buffer_start = 0
            self.block = None
            self.offsets.clear()

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        if self.cast_blocks:
            logging.info("GDS %s Aimdo cast reuse: blocks=%d fit_existing=%d max_block_request_mib=%.2f",
                         self.reader.role, self.cast_blocks, self.cast_fits, self.cast_peak / (1 << 20))
        if self.reader.role == "CLIP":
            mib = 1 << 20
            logging.info("GDS CLIP coverage: block_gds_mib=%.2f outside_queue_gds_mib=%.2f demand_mib=%.2f",
                         self.block_payload / mib, (self.reader.bytes - self.block_payload) / mib,
                         (self.reader.bytes - self.bytes_used) / mib)
        elif self.block0_calls:
            mib = 1 << 20
            logging.info("GDS DiT residency: block0_calls=%d block0_full_hits=%d block0_gds_mib=%.2f "
                         "block0_repeat_gds_mib=%.2f outside_queue_gds_mib=%.2f demand_mib=%.2f",
                         self.block0_calls, self.block0_full_hits, self.block0_payload / mib,
                         self.block0_repeat_payload / mib, (self.reader.bytes - self.block_payload) / mib,
                         (self.reader.bytes - self.bytes_used) / mib)
        logging.info("%s block prefetch: buffer_mib=%d queued=%d hit_tensors=%d hit_bytes=%d cufile_reads=%d cufile_bytes=%d "
                     "cufile_seconds=%.3f consumer_wait_seconds=%.3f buffer_wait_seconds=%.3f",
                     self.reader.log_prefix, self.capacity >> 20 if self.executor is not None else 0,
                     self.blocks_queued, self.tensors_used, self.bytes_used, self.counts.cufile_reads,
                     self.counts.cufile_bytes, self.counts.cufile_seconds, self.consumer_wait_seconds,
                     self.buffer_wait_seconds)
        if self.read_wall_seconds:
            logging.info("GDS %s prefetch I/O: threads=%d io_mib=%d read_wall_seconds=%.6f read_GBps=%.3f avg_inflight=%.2f",
                         self.reader.role, self.threads, self.io_mib, self.read_wall_seconds,
                         self.counts.cufile_bytes / self.read_wall_seconds / 1e9,
                         self.counts.cufile_seconds / self.read_wall_seconds)
        if self.segment_bytes:
            logging.info("GDS segmented block prefetch: segment_mib=%d segments_queued=%d",
                         self.segment_bytes >> 20, self.segments_queued)


@lru_cache(maxsize=1)
def _load_library(library):
    lib = ctypes.CDLL(os.fspath(library))
    version = getattr(lib, "comfy_gds_abi_version", None)
    if version is None or version() != 2:
        raise RuntimeError(f"GDS library version mismatch: {library}. Rebuild it with the current comfy/build_weight_gds.sh.")
    lib.comfy_gds_open.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.comfy_gds_open.restype = ctypes.c_void_p
    lib.comfy_gds_read.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t,
                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.comfy_gds_read.restype = ctypes.c_int
    lib.comfy_gds_finish.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ReadCounts), ctypes.c_char_p, ctypes.c_size_t]
    lib.comfy_gds_finish.restype = ctypes.c_int
    lib.comfy_gds_close.argtypes = [ctypes.c_void_p]
    lib.comfy_gds_close.restype = None
    return lib


class _WeightReader:
    def __init__(self, path, library, double_buffer, block_prefetch_mib=0, *, segment_mib=0, role="DiT"):
        self.path = os.path.realpath(path)
        self.role = role
        self.log_prefix = "GDS CLIP" if role == "CLIP" else "GDS"
        self.library = _library_path(library)
        self.double_buffer = double_buffer
        self.handle = None
        self.file_stat = None
        self.device = None
        self.error = ctypes.create_string_buffer(512)
        self.counts = _ReadCounts()
        self.tensors = 0
        self.bytes = 0
        self.seconds = 0.0
        self.block_prefetch = _BlockPrefetch(self, block_prefetch_mib << 20, segment_mib << 20) if block_prefetch_mib else None

    def matches(self, storage):
        return getattr(storage, "_comfy_source_path", None) == self.path

    def _open(self, fd, device):
        lib = _load_library(self.library)
        handle = lib.comfy_gds_open(fd, self.double_buffer, self.error, len(self.error))
        if handle is None:
            raise RuntimeError(f"GDS could not open {self.path}: {self.error.value.decode(errors='replace')}")
        self.lib = lib
        self.handle = handle
        self.device = device

    def source_fd(self, info):
        fd = info.file_ref if isinstance(info.file_ref, int) else info.file_ref.fileno()
        if self.file_stat is None:
            self.file_stat = os.stat(self.path)
        if not os.path.samestat(os.fstat(fd), self.file_stat):
            raise RuntimeError(f"GDS weight file changed since it was mapped: {self.path}")
        return fd

    def ensure_open(self, fd, device):
        if self.handle is None:
            self._open(fd, device)
        if device != self.device:
            raise RuntimeError("GDS weight reads require one CUDA device per prompt.")

    def read(self, info, destination, stream):
        start = perf_counter()
        fd = self.source_fd(info)
        with torch.cuda.device(destination.device):
            self.ensure_open(fd, destination.device)
            stream = torch.cuda.current_stream(destination.device) if stream is None else stream
            if self.block_prefetch is None or not self.block_prefetch.copy(info, destination, stream):
                status = self.lib.comfy_gds_read(self.handle, info.offset, info.size, destination.data_ptr(),
                                                stream.cuda_stream, self.error, len(self.error))
                if status:
                    raise RuntimeError(f"GDS read failed at offset {info.offset} in {self.path}: {self.error.value.decode(errors='replace')}")
        self.tensors += 1
        self.bytes += info.size
        self.seconds += perf_counter() - start

    def finish(self, release_block_buffer=False):
        if self.handle is None:
            return
        try:
            if self.block_prefetch is not None:
                self.block_prefetch.finish(release_block_buffer)
        finally:
            with torch.cuda.device(self.device):
                status = self.lib.comfy_gds_finish(self.handle, ctypes.byref(self.counts), self.error, len(self.error))
            if status:
                raise RuntimeError(f"GDS copy completion failed for {self.path}: {self.error.value.decode(errors='replace')}")

    def close(self, *, raise_errors=False):
        if self.handle is not None:
            try:
                self.finish(release_block_buffer=self.role == "CLIP")
            except RuntimeError:
                if raise_errors:
                    raise
                logging.exception("Failed to drain GDS %s weight copies at teardown", self.role)
            finally:
                if self.block_prefetch is not None:
                    self.block_prefetch.close()
                with torch.cuda.device(self.device):
                    self.lib.comfy_gds_close(self.handle)
                self.handle = None
        elif self.block_prefetch is not None:
            self.block_prefetch.close()
        logging.info("%s weight reads: tensors=%d payload_bytes=%d cufile_reads=%d cufile_bytes=%d eof_host_bytes=%d seconds=%.3f",
                     self.log_prefix, self.tensors, self.bytes, self.counts.cufile_reads, self.counts.cufile_bytes,
                     self.counts.eof_host_bytes, self.seconds)
        logging.info("%s weight timing: mode=%s cufile_seconds=%.3f d2d_cuda_seconds=%.3f cuda_waits=%d cuda_wait_seconds=%.3f",
                     self.log_prefix, "double-buffer" if self.double_buffer else "sync", self.counts.cufile_seconds,
                     self.counts.d2d_cuda_seconds, self.counts.cuda_waits, self.counts.cuda_wait_seconds)


@contextmanager
def prompt_reader(weight_file, library, double_buffer=False, block_prefetch_mib=0, *, segment_mib=0, role="DiT"):
    if weight_file is None:
        yield
        return
    reader = _WeightReader(weight_file, library, double_buffer, block_prefetch_mib, segment_mib=segment_mib, role=role)
    token = _reader.set(reader)
    completed = False
    try:
        yield
        completed = True
    finally:
        _reader.reset(token)
        # Report unconsumed I/O errors without masking an earlier workflow exception.
        reader.close(raise_errors=completed)
    if role == "CLIP" and not reader.tensors:
        logging.warning("GDS CLIP read no weights from %s. Check the checkpoint path, file slices and residency.", reader.path)
