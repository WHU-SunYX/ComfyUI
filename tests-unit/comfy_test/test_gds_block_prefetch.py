import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import torch

from comfy import weight_gds as gds


MIB = 1 << 20


class GdsBlockPrefetchTest(TestCase):
    def test_legacy_library(self):
        lib = Mock(spec=["comfy_gds_" + name for name in
                         ("allocate_prefetch", "prefetch", "copy_prefetched", "release_prefetch")])
        with patch.multiple(gds.args, gds_prefetch_threads=1, gds_prefetch_io_mib=16):
            self.assertIsNone(gds._bind_prefetch(lib, "legacy.so"))
        for threads, io in [(2, 16), (1, 4)]:
            with patch.multiple(gds.args, gds_prefetch_threads=threads, gds_prefetch_io_mib=io):
                with self.assertRaisesRegex(RuntimeError, "build_weight_gds.sh"):
                    gds._bind_prefetch(lib, "legacy.so")

    def test_wall_time_excludes_buffer_wait_and_overlapping_calls(self):
        with patch.multiple(gds.args, gds_prefetch_threads=4, gds_prefetch_io_mib=16):
            reader = gds._WeightReader("unused", None, True, 96)
        reader.lib = Mock()
        reader.lib.comfy_gds_prefetch.return_value = 0
        pool = reader.block_prefetch
        pool.counts.cufile_bytes = 1000000000
        pool.counts.cufile_seconds = 0.75
        event = Mock()
        with patch.object(torch.cuda, "device", return_value=nullcontext()), \
                patch.object(gds, "perf_counter", side_effect=[0, 1, 1, 1.25]):
            pool._read_block([], [event])
        event.synchronize.assert_called_once()
        self.assertEqual(pool.buffer_wait_seconds, 1)
        self.assertEqual(pool.read_wall_seconds, 0.25)
        with self.assertLogs(level="INFO") as logs:
            pool.close()
        self.assertIn("read_GBps=4.000 avg_inflight=3.00", logs.output[-1])

    def test_unconsumed_dit_error_closes_reader(self):
        with patch.object(torch.cuda, "device", return_value=nullcontext()):
            with self.assertRaisesRegex(RuntimeError, "short read"):
                with gds.prompt_reader("unused", None, True, 96):
                    reader = gds.current_reader()
                    reader.lib = Mock()
                    reader.lib.comfy_gds_finish.return_value = 0
                    reader.handle = 42
                    reader.block_prefetch.job = Mock()
                    reader.block_prefetch.job.result.side_effect = RuntimeError("short read")
        reader.lib.comfy_gds_close.assert_called_once_with(42)
        self.assertIsNone(gds.current_reader())

    @skipUnless(os.getenv("I2V_GDS_TEST_FILE"), "set I2V_GDS_TEST_FILE and I2V_GDS_TEST_LIB to test CUDA/cuFile")
    def test_gpu_bytes(self):
        # Read only. Exercise discontiguous slices, unaligned payloads, chunk tails,
        # a second block in the same allocation, and wraparound in segmented mode.
        path = os.environ["I2V_GDS_TEST_FILE"]
        library = os.environ["I2V_GDS_TEST_LIB"]
        self.assertGreaterEqual(os.stat(path).st_size, 80 * MIB)
        with open(path, "rb") as source:
            stream = torch.cuda.current_stream()
            for role, threads, io, segment in [("DiT", 1, 16, 0), ("CLIP", 2, 16, 0),
                                               ("DiT", 4, 16, 0), ("DiT", 4, 4, 24)]:
                with self.subTest(role=role, threads=threads, io=io, segment=segment), \
                        patch.multiple(gds.args, gds_prefetch_threads=threads, gds_prefetch_io_mib=io), \
                        gds.prompt_reader(path, library, True, 96, segment_mib=segment, role=role):
                    reader = gds.current_reader()
                    pool = reader.block_prefetch
                    for base in (0, 4 * MIB):
                        slices = [SimpleNamespace(file_ref=source, offset=base + 13, size=65 * MIB - 26),
                                  SimpleNamespace(file_ref=source, offset=base + 71 * MIB + 7, size=5 * MIB - 7)]
                        block = object()
                        self.assertTrue(pool.available())
                        pool.schedule(block, slices, stream.device)
                        with pool.consume(block):
                            for info in reversed(slices):
                                target = torch.empty(info.size, dtype=torch.uint8, device=stream.device)
                                reader.read(info, target, stream)
                                data = bytearray(os.pread(source.fileno(), info.size, info.offset))
                                self.assertTrue(torch.equal(target.cpu(), torch.frombuffer(data, dtype=torch.uint8)))
                    reader.finish(release_block_buffer=True)
                    self.assertEqual(pool.tensors_used, 4)
                    self.assertEqual(pool.counts.cufile_bytes, 140 * MIB)
                    self.assertEqual(pool.counts.cufile_reads, 2 * (19 if io == 4 else 6))
                    self.assertEqual(reader.counts.cufile_reads, 0)
                    self.assertGreater(pool.read_wall_seconds, 0)
