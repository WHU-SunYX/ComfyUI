from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from torch import nn

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops
from comfy.ldm.minimax import model as h3
from comfy.model_patcher import LowVramPatch
from comfy.weight_adapter.lora import LoRAAdapter


def make_attention(heads=5, device="cpu", hidden=96):
    # The in-place kitchen RoPE kernel requires frozen norm weights, including in tests.
    return h3.Attention(hidden, heads, 128, 1e-5, dtype=torch.bfloat16, device=device, operations=nn).requires_grad_(False)


class H3AttentionChunkTest(TestCase):
    def check_attention(self, device, heads, chunks, hidden=96):
        attn = make_attention(heads, device, hidden)
        x = torch.randn(129, hidden, device=device, dtype=torch.bfloat16)
        original = x.clone()
        rope = h3.rope_rotation_table(torch.randn(129, 96, device=device), x.dtype)
        attend = h3.optimized_attention
        seen = []
        outputs = []

        def record(q, k, v, count, **kwargs):
            for tensor in (q, k, v):
                self.assertEqual(tuple(tensor.peek().shape), (1, count, len(x), 128))
            seen.append(count)
            return attend(q, k, v, count, **kwargs)

        attn.out_proj.register_forward_pre_hook(lambda _, inputs: outputs.append(tuple(inputs[0].shape)))
        with torch.set_grad_enabled(False), patch.object(h3, "optimized_attention", record):
            expected = attn(x, rope)
            self.assertEqual(seen, [heads])
            for chunk in chunks:
                with self.subTest(chunk=chunk):
                    seen.clear()
                    outputs.clear()
                    attn.chunk_heads = chunk
                    actual = attn(x, rope)
                    self.assertEqual(seen, [min(chunk, heads - i) for i in range(0, heads, chunk)])
                    self.assertEqual(outputs, [(len(x), heads * 128)])
                    torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.016)
                    torch.testing.assert_close(x, original, rtol=0, atol=0)

    def test_full_sequence_and_tail(self):
        self.check_attention("cpu", 5, (1, 2, 4, 5, 8))

    @skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires CUDA BF16")
    def test_cuda_h3_heads(self):
        self.check_attention("cuda", 56, (14, 13), hidden=5376)

    def test_prefetched_projection_resolved_once_and_released_on_error(self):
        attn = make_attention()
        x = torch.randn(9, 96, dtype=torch.bfloat16)
        with torch.set_grad_enabled(False):
            expected = attn(x)
            attn.chunk_heads = 2
            weight = attn.qkv_proj.weight.detach()
            attn.qkv_proj.to("meta")
            attn.qkv_proj.comfy_cast_weights = True
            self.assertIsNotNone(attn._chunk_skip_reason(x, {}))
            attn.qkv_proj._prefetch = {"signature": None}
            for interrupt in (False, True):
                with patch.object(comfy.ops, "cast_bias_weight", return_value=(weight, None, (None, None, None))) as cast, \
                     patch.object(comfy.ops, "uncast_bias_weight") as release:
                    if interrupt:
                        with patch.object(h3, "optimized_attention", side_effect=RuntimeError("interrupted")):
                            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                                attn(x)
                    else:
                        torch.testing.assert_close(attn(x), expected, rtol=0.016, atol=0.016)
                    cast.assert_called_once_with(attn.qkv_proj, x, offloadable=True)
                    release.assert_called_once()

    def test_custom_paths_keep_original_projection(self):
        attn = make_attention()
        attn.chunk_heads = 2
        x = torch.randn(9, 96, dtype=torch.bfloat16)
        with torch.set_grad_enabled(True):
            self.assertIsNotNone(attn._chunk_skip_reason(x, {}))
        with torch.set_grad_enabled(False):
            self.assertIsNotNone(attn._chunk_skip_reason(x.float(), {}))
            self.assertIsNotNone(attn._chunk_skip_reason(x, {"optimized_attention_override": object()}))
            self.assertIsNotNone(attn._chunk_skip_reason(x, {"patches_replace": {"dit": {"block": object()}}}))
            attn.qkv_proj.weight_lowvram_function = object()
            self.assertIsNotNone(attn._chunk_skip_reason(x, {}))
            attn.qkv_proj.weight_lowvram_function = None
            seen = []
            attn.qkv_proj.register_forward_hook(lambda _, inputs, out: seen.append(tuple(out.shape)))
            attn(x)
            self.assertEqual(seen, [(len(x), 3 * 5 * 128)])

    def test_only_video_dit_uses_the_option(self):
        with patch.object(args, "h3_attn_chunk_heads", 2):
            for audio, chunk in [(4, 2), (None, 0)]:
                model = h3.MiniMaxH3Model(hidden_size=32, num_layers=1, token_refiner_num_layers=1,
                                          num_attention_heads=4, attention_head_dim=8, ffn_hidden_size=64,
                                          time_embed_dim=16, time_embed_hidden_size=16, audio_latents_dim=audio,
                                          dtype=torch.bfloat16, device="cpu", operations=nn)
                self.assertEqual(model.blocks[0].attn.chunk_heads, chunk)
                self.assertEqual(model.token_refiner.blocks[0].attn.chunk_heads, 0)


def lora_projection(original, key, mode):
    base = original.weight.detach()
    out_dim, in_dim = base.shape
    up = torch.randn(out_dim, 4, device=base.device, dtype=base.dtype) * 0.0625
    down = torch.randn(4, in_dim, device=base.device, dtype=base.dtype) * 0.0625
    adapter = LoRAAdapter(set(), (up, down, 4.0, None, None, None))
    lowvram = LowVramPatch(key, {key: [(0.5, adapter, 1.0, None, None)]})
    layer = comfy.ops.manual_cast.Linear(in_dim, out_dim, bias=False, device="meta", dtype=base.dtype)
    if mode == "on_device":
        layer.weight = nn.Parameter(base.clone(), requires_grad=False)
        layer.weight_function = [lowvram]
    else:
        # Supply the packed bytes normally filled by block prefetch. Use the real
        # VBAR resolver, prepared adapter and BF16 weight calculation.
        layer.weight = nn.Parameter(torch.empty_like(base, device="meta"), requires_grad=False)
        layer.seed_key = key
        layer._v = object()
        layer._prefetch = {
            "resident": False, "signature": 1 if mode == "resident" else None, "needs_cast": False,
            "xfer_dest": base.clone().view(torch.uint8).flatten(), "cast_geometry": [base, None],
        }
        lowvram.prepare(torch.empty(lowvram.memory_required(), device=base.device, dtype=torch.uint8), None)
        layer.weight_lowvram_function = lowvram
    return layer, base + (up @ down) * 0.5


class H3LoRAAttentionChunkTest(TestCase):
    def check_lora(self, device, heads, chunk, mode):
        attn = make_attention(heads, device)
        x = torch.randn(67, 96, device=device, dtype=torch.bfloat16)
        rope = h3.rope_rotation_table(torch.randn(len(x), 96, device=device), x.dtype)
        with torch.set_grad_enabled(False):
            qkv, wqkv = lora_projection(attn.qkv_proj, "qkv", mode)
            out, wo = lora_projection(attn.out_proj, "out", mode)
            attn.qkv_proj.weight = nn.Parameter(wqkv, requires_grad=False)
            attn.out_proj.weight = nn.Parameter(wo, requires_grad=False)
            expected = attn(x, rope)
            attn.qkv_proj, attn.out_proj = qkv, out
            attn.chunk_heads = chunk
            outputs = []
            out.register_forward_pre_hook(lambda _, inputs: outputs.append(tuple(inputs[0].shape)))
            with patch("comfy.model_management.is_device_cpu", return_value=False), \
                    patch.object(comfy.ops, "cast_modules_with_vbar", side_effect=AssertionError("refetch")), \
                    patch.object(comfy.ops, "cast_bias_weight", wraps=comfy.ops.cast_bias_weight) as cast, \
                    patch.object(comfy.lora, "calculate_weight", wraps=comfy.lora.calculate_weight) as merge, \
                    patch.object(h3, "optimized_attention", wraps=h3.optimized_attention) as attend:
                actual = attn(x, rope)
                self.assertEqual([c.args[0] for c in cast.call_args_list], [qkv, out])
                self.assertEqual([c.args[2] for c in merge.call_args_list], ["qkv", "out"])
                self.assertEqual([c.args[3] for c in attend.call_args_list],
                                 [min(chunk, heads - i) for i in range(0, heads, chunk)])
                self.assertEqual(outputs, [(len(x), heads * 128)])
                torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.016)
                if mode == "resident":
                    merge.reset_mock()
                    torch.testing.assert_close(attn(x, rope), expected, rtol=0.016, atol=0.016)
                    merge.assert_not_called()

    def test_cpu_lora(self):
        for mode in ("streamed", "resident", "on_device"):
            with self.subTest(mode=mode):
                self.check_lora("cpu", 5, 2, mode)
        self.check_lora("cpu", 56, 14, "streamed")

    @skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires CUDA BF16")
    def test_cuda_lora(self):
        self.check_lora("cuda", 56, 14, "streamed")
        self.check_lora("cuda", 56, 13, "resident")

    def test_interruption_releases_patched_qkv(self):
        attn = make_attention()
        attn.chunk_heads = 2
        attn.qkv_proj, _ = lora_projection(attn.qkv_proj, "qkv", "streamed")
        x = torch.randn(9, 96, dtype=torch.bfloat16)
        with torch.set_grad_enabled(False), patch("comfy.model_management.is_device_cpu", return_value=False), \
                patch.object(comfy.ops, "run_every_op", side_effect=[None, RuntimeError("interrupted")]), \
                patch.object(comfy.ops, "uncast_bias_weight", wraps=comfy.ops.uncast_bias_weight) as release, \
                patch.object(attn.out_proj, "forward") as output:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                attn(x)
            release.assert_called_once()
            self.assertIs(release.call_args.args[0], attn.qkv_proj)
            output.assert_not_called()

    def test_patched_projection_guards(self):
        attn = make_attention()
        attn.chunk_heads = 2
        x = torch.randn(9, 96, dtype=torch.bfloat16)
        proj, _ = lora_projection(attn.qkv_proj, "qkv", "streamed")
        attn.qkv_proj = proj
        with torch.set_grad_enabled(False), patch("comfy.model_management.is_device_cpu", return_value=False):
            self.assertIsNone(attn._chunk_skip_reason(x, {}))
            with patch.object(proj, "_prefetch", None):
                self.assertIsNotNone(attn._chunk_skip_reason(x, {}))
            with patch.object(proj, "weight_function", [lambda w: w]):
                self.assertIsNotNone(attn._chunk_skip_reason(x, {}))
            with patch.object(proj, "weight_lowvram_function", object()):
                self.assertIsNotNone(attn._chunk_skip_reason(x, {}))
            proj.register_forward_pre_hook(lambda *_: None)
            self.assertIsNotNone(attn._chunk_skip_reason(x, {}))
