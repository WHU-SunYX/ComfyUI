from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from comfy import weight_gds


class ClipGdsTest(TestCase):
    def test_clip_reader_restores_dit_on_interrupt(self):
        with weight_gds.prompt_reader("dit.safetensors", None, True, 1536, segment_mib=128):
            dit = weight_gds.current_reader()
            dit.bytes = 42
            with self.assertRaisesRegex(ValueError, "interrupt"):
                with weight_gds.prompt_reader("clip.safetensors", None, True, 960, role="CLIP"):
                    clip = weight_gds.current_reader()
                    self.assertFalse(clip.matches(SimpleNamespace(_comfy_source_path=dit.path)))
                    self.assertTrue(clip.matches(SimpleNamespace(_comfy_source_path=clip.path)))
                    self.assertEqual(clip.block_prefetch.capacity, 960 << 20)
                    self.assertEqual(clip.block_prefetch.segment_bytes, 0)
                    self.assertEqual(clip.bytes, 0)
                    raise ValueError("interrupt")
            self.assertIs(weight_gds.current_reader(), dit)
            self.assertEqual(dit.block_prefetch.capacity, 1536 << 20)
            self.assertEqual(dit.block_prefetch.segment_bytes, 128 << 20)
            self.assertEqual(dit.bytes, 42)
        self.assertIsNone(weight_gds.current_reader())

    def test_clip_only_demand_reads(self):
        with weight_gds.prompt_reader("clip.safetensors", None, role="CLIP"):
            reader = weight_gds.current_reader()
            self.assertIsNone(reader.block_prefetch)
            reader.tensors = 1
        self.assertIsNone(weight_gds.current_reader())

    def test_unconsumed_worker_failure_propagates_before_returning_conditioning(self):
        lib = Mock()
        lib.comfy_gds_finish.return_value = 0
        lib.comfy_gds_release_prefetch.return_value = 0
        with patch.object(weight_gds.torch.cuda, "device", return_value=nullcontext()):
            with self.assertRaisesRegex(RuntimeError, "failed read"):
                with weight_gds.prompt_reader("clip.safetensors", None, True, 960, role="CLIP"):
                    reader = weight_gds.current_reader()
                    reader.lib = lib
                    reader.handle = 123
                    reader.device = "cuda:0"
                    reader.block_prefetch.allocated = True
                    reader.block_prefetch.job = Mock()
                    reader.block_prefetch.job.result.side_effect = RuntimeError("failed read")
        lib.comfy_gds_release_prefetch.assert_called_once()
        lib.comfy_gds_finish.assert_called_once()
        lib.comfy_gds_close.assert_called_once_with(123)
        self.assertIsNone(reader.handle)
        self.assertIsNone(weight_gds.current_reader())
