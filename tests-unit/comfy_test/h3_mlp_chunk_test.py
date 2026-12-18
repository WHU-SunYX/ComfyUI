from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from torch import nn

from comfy.cli_args import args
from comfy.ldm.minimax.model import DiTBlock, MiniMaxH3Model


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
