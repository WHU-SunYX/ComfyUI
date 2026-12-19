from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from comfy.cli_args import args, parser

if not torch.cuda.is_available():
    args.cpu = True

from comfy import memory_management, model_patcher, sd, weight_gds


class VAEPageCacheTest(TestCase):
    def test_opt_in_and_vae_clone(self):
        self.assertFalse(parser.parse_args([]).vae_drop_weight_page_cache)
        options = parser.parse_args(["--vae-drop-weight-page-cache"])
        self.assertTrue(options.vae_drop_weight_page_cache)
        self.assertFalse(options.clip_drop_weight_page_cache)
        vae = sd.VAE(sd={"pixel_space_vae": torch.tensor(1.0)}, device=torch.device("cpu"), dtype=torch.float32)
        self.assertTrue(vae.patcher.is_vae)
        self.assertTrue(vae.clone().patcher.is_vae)

    def test_dynamic_load_isolates_roles_and_resets_reused_state(self):
        device = torch.device("cuda:0")
        state = {"hostbufs_initialized": True, "mark_weight_reads_cold": False}
        model = torch.nn.Module()
        model.model_loaded_weight_memory = 0
        model.dynamic_pins = {device: state}
        p = Mock(model=model, load_device=device, backup={})
        p.use_ejected.return_value = nullcontext()
        p._vbar_get.return_value = None
        p._load_list.return_value = []
        p.get_all_callbacks.return_value = []
        for platform, vae, clip in [("linux", True, False), ("linux", False, True),
                                    ("linux", True, True), ("linux", False, False), ("win32", True, True)]:
            with patch.object(model_patcher, "sys", SimpleNamespace(platform=platform)), \
                    patch.multiple(args, vae_drop_weight_page_cache=vae, clip_drop_weight_page_cache=clip):
                for role, enabled in [("vae", vae), ("clip", clip), ("dit", False)]:
                    with self.subTest(platform=platform, role=role, vae=vae, clip=clip):
                        p.is_vae, p.is_clip = role == "vae", role == "clip"
                        model_patcher.ModelPatcherDynamic.load(p, device)
                        self.assertEqual(state["mark_weight_reads_cold"], platform == "linux" and enabled)

    def test_only_direct_file_reads_receive_the_hint(self):
        src = torch.empty(64, dtype=torch.uint8)
        file = object()
        src.untyped_storage()._comfy_tensor_file_slice = memory_management.TensorFileSlice(file, None, 8192, 64)
        dst = SimpleNamespace(device=torch.device("cuda:0"), numel=lambda: 64, element_size=lambda: 1, data_ptr=lambda: 123)
        reader = Mock()
        reader.matches.return_value = False
        with patch.object(weight_gds, "current_reader", return_value=reader), \
                patch.object(memory_management.comfy_aimdo.host_buffer, "read_file_to_device") as read:
            for cold in (False, True):
                self.assertTrue(memory_management.read_tensor_file_slice_into(src, dst, mark_cold=cold))
                read.assert_called_once_with(file, 8192, 64, 0, 123, 0, mark_cold=cold)
                read.reset_mock()
            self.assertFalse(memory_management.read_tensor_file_slice_into(src[1:], dst, mark_cold=True))
            reader.matches.return_value = True
            self.assertTrue(memory_management.read_tensor_file_slice_into(src, dst, mark_cold=True))
            reader.read.assert_called_once()
            read.assert_not_called()
