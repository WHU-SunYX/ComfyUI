from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from torch import nn

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops
from comfy.ldm.minimax import model as h3


def make_attention(heads=5, device="cpu", hidden=96):
    return h3.Attention(hidden, heads, 128, 1e-5, dtype=torch.bfloat16, device=device, operations=nn)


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
