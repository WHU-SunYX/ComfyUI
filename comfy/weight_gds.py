import ctypes
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import torch


_reader = ContextVar("gds_weight_reader", default=None)


def current_reader():
    return _reader.get()


def _library_path(library):
    if library is not None:
        return Path(library).resolve()
    return Path(__file__).with_name("libcomfy_weight_gds.so")


def check_paths(weight_file, library, double_buffer):
    if not Path(weight_file).is_file():
        raise SystemExit(f"GDS weight file does not exist: {weight_file}")
    library = _library_path(library)
    if not library.is_file():
        raise SystemExit(f"GDS library does not exist: {library}. Build it with comfy/build_weight_gds.sh.")
    try:
        _load_library(library)
    except (OSError, RuntimeError) as e:
        raise SystemExit(str(e)) from e
    logging.info("GDS enabled for %s, double_buffer=%s (CUDA graphs disabled)",
                 os.path.realpath(weight_file), double_buffer)


class _ReadCounts(ctypes.Structure):
    _fields_ = [("cufile_reads", ctypes.c_uint64), ("cufile_bytes", ctypes.c_uint64),
                ("eof_host_bytes", ctypes.c_uint64), ("cuda_waits", ctypes.c_uint64),
                ("cufile_seconds", ctypes.c_double), ("d2d_cuda_seconds", ctypes.c_double),
                ("cuda_wait_seconds", ctypes.c_double)]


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
    def __init__(self, path, library, double_buffer):
        self.path = os.path.realpath(path)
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

    def read(self, info, destination, stream):
        start = perf_counter()
        fd = info.file_ref if isinstance(info.file_ref, int) else info.file_ref.fileno()
        if self.file_stat is None:
            self.file_stat = os.stat(self.path)
        if not os.path.samestat(os.fstat(fd), self.file_stat):
            raise RuntimeError(f"GDS weight file changed since it was mapped: {self.path}")
        with torch.cuda.device(destination.device):
            if self.handle is None:
                self._open(fd, destination.device)
            if destination.device != self.device:
                raise RuntimeError("GDS weight reads require one CUDA device per prompt.")
            stream = torch.cuda.current_stream(destination.device) if stream is None else stream
            status = self.lib.comfy_gds_read(self.handle, info.offset, info.size, destination.data_ptr(),
                                            stream.cuda_stream, self.error, len(self.error))
        if status:
            raise RuntimeError(f"GDS read failed at offset {info.offset} in {self.path}: {self.error.value.decode(errors='replace')}")
        self.tensors += 1
        self.bytes += info.size
        self.seconds += perf_counter() - start

    def finish(self):
        if self.handle is None:
            return
        with torch.cuda.device(self.device):
            status = self.lib.comfy_gds_finish(self.handle, ctypes.byref(self.counts), self.error, len(self.error))
        if status:
            raise RuntimeError(f"GDS copy completion failed for {self.path}: {self.error.value.decode(errors='replace')}")

    def close(self):
        if self.handle is not None:
            try:
                self.finish()
            except RuntimeError:
                logging.exception("Failed to drain GDS weight copies at prompt teardown")
            finally:
                with torch.cuda.device(self.device):
                    self.lib.comfy_gds_close(self.handle)
                self.handle = None
        logging.info("GDS weight reads: tensors=%d payload_bytes=%d cufile_reads=%d cufile_bytes=%d eof_host_bytes=%d seconds=%.3f",
                     self.tensors, self.bytes, self.counts.cufile_reads, self.counts.cufile_bytes,
                     self.counts.eof_host_bytes, self.seconds)
        logging.info("GDS weight timing: mode=%s cufile_seconds=%.3f d2d_cuda_seconds=%.3f cuda_waits=%d cuda_wait_seconds=%.3f",
                     "double-buffer" if self.double_buffer else "sync", self.counts.cufile_seconds,
                     self.counts.d2d_cuda_seconds, self.counts.cuda_waits, self.counts.cuda_wait_seconds)


@contextmanager
def prompt_reader(weight_file, library, double_buffer=False):
    if weight_file is None:
        yield
        return
    reader = _WeightReader(weight_file, library, double_buffer)
    token = _reader.set(reader)
    try:
        yield
    finally:
        _reader.reset(token)
        reader.close()
