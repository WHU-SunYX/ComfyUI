from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from torch import nn

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops
from comfy.ldm.minimax.model import DiTBlock, MiniMaxH3Model
from comfy.model_patcher import LowVramPatch
from comfy.weight_adapter.lora import LoRAAdapter


def make_block(device="cpu", dtype=torch.bfloat16):
    return DiTBlock(32, 2, 16, 64, 16, 1e-5, 1e-5, dtype=dtype, device=device, operations=nn)


class H3MLPChunkTest(TestCase):
    def check_block(self, device):
        block = make_block(device)
        x = torch.randn(13, 32, device=device, dtype=torch.bfloat16)
        mod = torch.randn(3, 6 * 32, device=device, dtype=x.dtype) * 0.25
        segments = [(0, 3, 0), (3, 8, torch.tensor([1, 2, 0, 2, 1], device=device)), (8, 13, 2)]
        sizes = []
        block.mlp.fc1.register_forward_pre_hook(lambda _, inputs: sizes.append(inputs[0].shape[0]))

        def run(chunk):
            block.mlp_chunk_tokens = chunk
            sizes.clear()
            return block(x.clone(), None, segments, None, attention=lambda h, **kw: h * 0.25, adaln_rows=mod)

        for release in (False, True):
            with patch.object(args, "h3_release_fc1_output", release), torch.set_grad_enabled(False):
                expected = run(0)
                self.assertEqual(sizes, [13])
                for chunk, parts in [(5, [5, 5, 3]), (1, [1] * 13), (13, [13]), (20, [13])]:
                    with self.subTest(chunk=chunk, release=release):
                        actual = run(chunk)
                        self.assertEqual(sizes, parts)
                        torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.016)

    def test_cpu_block(self):
        self.check_block("cpu")

    @skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires CUDA BF16")
    def test_cuda_block(self):
        self.check_block("cuda")

    def test_scratch_reuse_and_fallbacks(self):
        block = make_block()
        block.mlp_chunk_tokens = 4
        x = torch.randn(12, 32, dtype=torch.bfloat16)
        with torch.set_grad_enabled(False):
            scratch = x.clone()
            self.assertIs(block._run_mlp(scratch, 1), scratch)
            torch.testing.assert_close(scratch, block.mlp(x), rtol=0.016, atol=0.016)
            block.mlp.fc2.to("meta")
            with patch.object(block.mlp, "forward", side_effect=lambda rows: rows.clone()) as forward:
                block._run_mlp(x, 1)
                forward.assert_called_once_with(x)
                block.mlp.fc2._prefetch = {"signature": None}
                forward.reset_mock()
                block._run_mlp(x, 1)
                self.assertEqual([call.args[0].shape[0] for call in forward.call_args_list], [4, 4, 4])

    def test_grad_or_fp32_uses_single_call(self):
        for grad, dtype in [(True, torch.bfloat16), (False, torch.float32)]:
            block = make_block(dtype=dtype)
            block.mlp_chunk_tokens = 4
            x = torch.randn(9, 32, dtype=dtype)
            with torch.set_grad_enabled(grad), patch.object(block.mlp, "forward", wraps=block.mlp.forward) as forward:
                self.assertIsNot(block._run_mlp(x, 1), x)
                forward.assert_called_once_with(x)

    def test_video_only(self):
        with patch.object(args, "h3_mlp_chunk_tokens", 4):
            for audio, chunk in [(4, 4), (None, 0)]:
                model = MiniMaxH3Model(hidden_size=32, num_layers=1, token_refiner_num_layers=1,
                                       num_attention_heads=2, attention_head_dim=16, ffn_hidden_size=64,
                                       time_embed_dim=16, time_embed_hidden_size=16, audio_latents_dim=audio,
                                       dtype=torch.bfloat16, device="cpu", operations=nn)
                self.assertEqual(model.blocks[0].mlp_chunk_tokens, chunk)


def make_lora_block(device="cpu", patched=("fc1", "fc2"), resident=False):
    # Stand in for the two independent, already transferred slices of a prefetched block.
    block = make_block(device)
    block.mlp_chunk_tokens = 5
    weights = []
    for name in ("fc1", "fc2"):
        base = getattr(block.mlp, name).weight.detach()
        out_dim, in_dim = base.shape
        layer = comfy.ops.manual_cast.Linear(in_dim, out_dim, bias=False, device="meta", dtype=base.dtype)
        layer.weight = nn.Parameter(torch.empty_like(base, device="meta"))
        setattr(block.mlp, name, layer)
        layer._v = object()
        layer.seed_key = name
        layer._prefetch = {
            "resident": False, "signature": 1 if resident else None, "needs_cast": False,
            "xfer_dest": base.clone().view(torch.uint8).flatten(), "cast_geometry": [base, None],
        }
        if name in patched:
            up = torch.randn(out_dim, 4, dtype=base.dtype, device=device) * 0.125
            down = torch.randn(4, in_dim, dtype=base.dtype, device=device) * 0.125
            adapter = LoRAAdapter(set(), (up, down, 4.0, None, None, None))
            lowvram = LowVramPatch(name, {name: [(0.5, adapter, 1.0, None, None)]})
            lowvram.prepare(torch.empty(lowvram.memory_required(), device=device, dtype=torch.uint8), None)
            layer.weight_lowvram_function = lowvram
            base = base + (up @ down) * 0.5
        weights.append(base)
    return block, weights


class H3LoRAMLPChunkTest(TestCase):
    def check_lora(self, device):
        x = torch.randn(13, 32, device=device, dtype=torch.bfloat16)
        # Exercise the real VBAR resolver and LowVramPatch even on CPU.
        with torch.set_grad_enabled(False), patch("comfy.model_management.is_device_cpu", return_value=False):
            for release in (False, True):
                for patched in (("fc1",), ("fc2",), ("fc1", "fc2")):
                    with self.subTest(release=release, patched=patched), patch.object(args, "h3_release_fc1_output", release):
                        block, (w1, w2) = make_lora_block(device, patched)
                        projected = nn.functional.linear(x, w1)
                        gate, up = projected.chunk(2, dim=-1)
                        expected = nn.functional.linear(nn.functional.silu(gate) * up, w2)
                        scratch = x.clone()
                        with patch.object(comfy.ops, "cast_bias_weight", wraps=comfy.ops.cast_bias_weight) as casts, \
                                patch.object(comfy.ops, "cast_modules_with_vbar", side_effect=AssertionError("refetch")), \
                                patch.object(nn.functional, "linear", wraps=nn.functional.linear) as gemms:
                            actual = block._run_mlp(scratch, 0)
                        self.assertIs(actual, scratch)
                        self.assertEqual([c.args[0] for c in casts.call_args_list], [block.mlp.fc1, block.mlp.fc2])
                        self.assertEqual([len(c.args[0]) for c in gemms.call_args_list], [5, 5, 5, 5, 3, 3])
                        torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.016)

    def test_cpu_lora(self):
        self.check_lora("cpu")

    @skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires CUDA BF16")
    def test_cuda_lora(self):
        self.check_lora("cuda")

    def test_on_device_lowvram_functions_leave_base_weights_intact(self):
        block, _ = make_lora_block()
        layers = (block.mlp.fc1, block.mlp.fc2)
        originals = []
        for layer in layers:
            base = layer._prefetch["xfer_dest"].view(torch.bfloat16).view(layer.weight.shape)
            originals.append(base.clone())
            layer.weight = nn.Parameter(base)
            layer.weight_function = [layer.weight_lowvram_function]
            del layer._v, layer._prefetch, layer.weight_lowvram_function
        x = torch.randn(13, 32, dtype=torch.bfloat16)
        with torch.set_grad_enabled(False):
            expected = block.mlp(x)
            with patch.object(comfy.lora, "calculate_weight", wraps=comfy.lora.calculate_weight) as merge:
                scratch = x.clone()
                self.assertIs(block._run_mlp(scratch, 1), scratch)
                self.assertEqual(merge.call_count, 2)
            torch.testing.assert_close(scratch, expected, rtol=0.016, atol=0.016)
            for layer, original in zip(layers, originals):
                self.assertTrue(torch.equal(layer.weight, original))

    def test_custom_weight_function_uses_full_mlp(self):
        block, _ = make_lora_block()
        calls = []
        block.mlp.fc1.weight_function = [lambda w: calls.append(w.shape) or w]
        with torch.set_grad_enabled(False), patch("comfy.model_management.is_device_cpu", return_value=False):
            x = torch.randn(13, 32, dtype=torch.bfloat16)
            self.assertIsNot(block._run_mlp(x, 0), x)
        self.assertEqual(calls, [block.mlp.fc1.weight.shape])

    def test_resident_hit_does_not_reapply(self):
        block, _ = make_lora_block(resident=True)
        x = torch.randn(13, 32, dtype=torch.bfloat16)
        with torch.set_grad_enabled(False), patch("comfy.model_management.is_device_cpu", return_value=False):
            expected = block.mlp(x)
            self.assertTrue(all(layer._prefetch["resident"] for layer in (block.mlp.fc1, block.mlp.fc2)))
            with patch.object(LowVramPatch, "__call__", side_effect=AssertionError("double patch")):
                actual = block._run_mlp(x.clone(), 0)
            torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.016)

    def test_interruption_releases_both_contexts(self):
        block, _ = make_lora_block()
        with torch.set_grad_enabled(False), patch("comfy.model_management.is_device_cpu", return_value=False), \
                patch.object(comfy.ops, "run_every_op", side_effect=[None, RuntimeError("interrupted")]), \
                patch.object(comfy.ops, "uncast_bias_weight", wraps=comfy.ops.uncast_bias_weight) as uncast:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                block._run_mlp(torch.randn(13, 32, dtype=torch.bfloat16), 1)
            self.assertEqual([c.args[0] for c in uncast.call_args_list], [block.mlp.fc2, block.mlp.fc1])

    def test_forward_hook_falls_back_to_full_mlp(self):
        block, _ = make_lora_block()
        sizes = []
        block.mlp.fc1.register_forward_pre_hook(lambda _, inputs: sizes.append(len(inputs[0])))
        with torch.set_grad_enabled(False), patch("comfy.model_management.is_device_cpu", return_value=False):
            block._run_mlp(torch.randn(13, 32, dtype=torch.bfloat16), 0)
        self.assertEqual(sizes, [13])
