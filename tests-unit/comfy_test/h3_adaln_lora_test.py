from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from torch import nn

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops
from comfy.ldm.minimax import model as h3
from comfy.model_base import MiniMaxH3
from comfy.model_patcher import LowVramPatch, ModelPatcher
from comfy.weight_adapter.lora import LoRAAdapter


class StubAttention(nn.Module):
    def forward(self, x, **kwargs):
        return x * 0.5


def make_patcher(device):
    base = MiniMaxH3.__new__(MiniMaxH3)
    nn.Module.__init__(base)
    base.concat_keys = ()
    base.current_patcher = base.latent_shapes = base.manual_cast_dtype = None
    model = base.diffusion_model = h3.MiniMaxH3Model(
        hidden_size=8, num_layers=2, token_refiner_num_layers=0, num_attention_heads=1,
        attention_head_dim=8, ffn_hidden_size=8, timestep_input_dim=8, time_embed_hidden_size=8,
        time_embed_dim=8, dtype=torch.bfloat16, device=device, operations=nn)
    model.requires_grad_(False)
    model.rope.inv_freq.zero_()
    patcher = ModelPatcher(base, device, "cpu")
    patcher.is_dynamic = lambda: True
    for i, block in enumerate(model.blocks):
        block.attn, block.mlp = StubAttention(), nn.Identity()
        prefix = f"diffusion_model.blocks.{i}.adaln_proj.linear."
        w, b = block.adaln_proj.linear.parameters()
        up, down = torch.randn_like(w[:, :4]) / 8, torch.randn_like(w[:4]) / 8
        bias = torch.randn_like(b) / 8
        adapter = LoRAAdapter(set(), (up, down, 4.0, None, None, None))
        patcher.add_patches({prefix + "weight": adapter, prefix + "bias": ("diff", (bias,))}, 0.5)

        # Supply bytes normally gathered by GDS. Block 0 gets a VBAR slot, block 1 streams.
        layer = comfy.ops.manual_cast.Linear(8, len(b), dtype=w.dtype, device="meta")
        layer.weight = nn.Parameter(torch.empty_like(w, device="meta"), requires_grad=False)
        layer.bias = nn.Parameter(torch.empty_like(b, device="meta"), requires_grad=False)
        layer._v, layer.seed_key = object(), prefix
        dest = torch.empty(comfy.memory_management.vram_aligned_size([w, b]), device=device, dtype=torch.uint8)
        comfy.model_management.cast_to_gathered([w, b], dest)
        layer._prefetch = {"resident": False, "signature": 1 if i == 0 else None,
                           "needs_cast": False, "xfer_dest": dest, "cast_geometry": [w, b]}
        for name in ("weight", "bias"):
            fn = LowVramPatch(prefix + name, patcher.patches)
            fn.prepare(torch.empty(fn.memory_required(), dtype=torch.uint8, device=device), None)
            setattr(layer, name + "_lowvram_function", fn)
        block.adaln_proj.linear = layer
    base.current_weight_patches_uuid = patcher.patches_uuid
    patcher.pre_run()
    return patcher


class H3AdaLNLoRATest(TestCase):
    def check_schedule(self, device, steps):
        patcher = make_patcher(device)
        model = patcher.model.diffusion_model
        with patch.object(args, "h3_adaln_precompute", 384):
            cond = patcher.model.extra_conds(device=device, cross_attn=torch.zeros(1, 2, 8),
                                             latent_shapes=[(1, 24, 1, 2, 2), (1, 32, 2, 1)])
        payload = cond["minimax_payload"].cond
        cache, layout = payload["adaln_precompute"], payload["layout"]
        self.assertTrue(cache.check_weights(model))
        x = torch.randn(layout.seq_len, 8, dtype=torch.bfloat16, device=device)
        sigmas = torch.linspace(1., 0., steps + 1, device=device)
        segments = [(0, 2, 1), (2, 4, 2), (4, 5, 0)]
        emb = model._time_embedding((0.,), x.device, x.dtype)
        pending = cache.prepare(model, sigmas, (0.,), layout, payload, (12., 3.), emb)
        self.assertEqual(len(pending), steps - 1)
        groups = []
        with patch("comfy.model_management.is_device_cpu", return_value=False), \
                patch("comfy.model_prefetch.make_prefetch_queue", side_effect=lambda g, *_: groups.append(g)), \
                patch.object(comfy.ops, "cast_modules_with_vbar", side_effect=AssertionError("refetch")), \
                patch.object(comfy.lora, "calculate_weight", wraps=comfy.lora.calculate_weight) as merge:
            actual = model._run_blocks(x.clone(), emb, segments, layout, {}, pending=pending)
            self.assertEqual(merge.call_count, 4)  # one weight and one bias per block
            self.assertFalse(cache.steps)
            cache.publish(pending)
            for i, block in enumerate(model.blocks):
                proj = block.adaln_proj
                layer = proj.linear
                w, b = layer._prefetch["cast_geometry"]
                up, down = layer.weight_lowvram_function.prepared_patches[0][1].weights[:2]
                bias = layer.bias_lowvram_function.prepared_patches[0][1][1][0]
                ref = nn.Linear(8, len(b), dtype=x.dtype, device=device)
                ref.weight.copy_(w + (up @ down) * 0.5)
                ref.bias.copy_(b + bias * 0.5)
                if i == 0:
                    torch.testing.assert_close(layer(emb), ref(emb), rtol=0, atol=0)
                proj.linear = ref
            expected = model._run_blocks(x.clone(), emb, segments, layout, {})
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            future = [(0, 2, 1), (2, 4, 5), (4, 5, 0)]
            for sigma in sigmas[1:-1]:
                key = (float(1 - sigma), float(1 - h3.time_shift_sigma(sigma, 12., 3.)))
                live = model._time_embedding(key, x.device, x.dtype)
                expected = model._run_blocks(x.clone(), live, future, layout, {})
                rows, compact, cached = cache.lookup(key, future, x.device, x.dtype)
                actual = model._run_blocks(x.clone(), cached, compact, layout, {}, adaln_rows=rows)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for block, roots in zip(model.blocks, groups[-1]):
                    self.assertNotIn(block.adaln_proj, roots)
            self.assertEqual((cache.hits, cache.misses, merge.call_count), (steps - 1, 0, 4))

    def test_streamed_and_resident(self):
        with torch.set_grad_enabled(False):
            for steps in (4, 8):
                self.check_schedule("cpu", steps)

    @skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires CUDA BF16")
    def test_cuda(self):
        with torch.set_grad_enabled(False):
            self.check_schedule("cuda", 8)

    def test_invalidation_and_hooks(self):
        p = make_patcher("cpu")
        base = p.model
        self.assertIsNone(base._adaln_precompute(384, object()))
        for field in ("hook_patches", "weight_wrapper_patches", "injections"):
            with patch.object(p, field, {"test": [object()]}):
                self.assertIsNone(base._adaln_precompute(384, None))
        cache = base._adaln_precompute(384, None)
        cache.steps = {"old": object()}
        with patch.object(base, "current_patcher", None):
            self.assertFalse(cache.check_weights(base.diffusion_model))
        self.assertFalse(cache.steps)
        key = "diffusion_model.blocks.0.adaln_proj.linear.weight"
        cache = base._adaln_precompute(384, None)
        p.add_patches({key: p.patches[key][0][1]}, strength_patch=0.25)
        base.current_weight_patches_uuid = p.patches_uuid
        self.assertFalse(cache.check_weights(base.diffusion_model))
        self.assertTrue(base._adaln_precompute(384, None).check_weights(base.diffusion_model))
        p.add_patches({key: object()})
        self.assertIsNone(base._adaln_precompute(384, None))

    def test_partial_prefetch_discards_table(self):
        p = make_patcher("cpu")
        model = p.model.diffusion_model
        model.blocks[1].adaln_proj.linear = nn.Linear(8, 144, dtype=torch.bfloat16)
        layout = h3.PackedLayout(2, 1, 2, 2, 1)
        x = torch.randn(layout.seq_len, 8, dtype=torch.bfloat16)
        with torch.set_grad_enabled(False), patch("comfy.model_management.is_device_cpu", return_value=False):
            emb = model._time_embedding((0.,), x.device, x.dtype)
            cache = p.model._adaln_precompute(384, None)
            pending = cache.prepare(model, torch.tensor([1., 0.5, 0.]), (0.,), layout, {}, (12., 3.), emb)
            self.assertTrue(pending)
            model._run_blocks(x, emb, [(0, 2, 1), (2, 4, 2), (4, 5, 0)], layout, {}, pending=pending)
            self.assertFalse(pending)
            self.assertFalse(cache.steps)

    def test_interruption_and_unsupported_projection(self):
        p = make_patcher("cpu")
        proj = p.model.diffusion_model.blocks[1].adaln_proj
        emb = torch.randn(1, 8, dtype=torch.bfloat16)
        pending = {1: ({}, torch.empty(1, 1, 48, dtype=emb.dtype), emb, torch.tensor([0]))}
        with torch.set_grad_enabled(False), patch("comfy.model_management.is_device_cpu", return_value=False), \
                patch.object(comfy.ops, "uncast_bias_weight", wraps=comfy.ops.uncast_bias_weight) as release:
            hook = proj.linear.register_forward_hook(lambda *_: None)
            copy = pending.copy()
            self.assertIsNone(proj.precompute_rows(emb, copy, 0))
            self.assertFalse(copy)
            release.assert_not_called()
            hook.remove()
            with patch.object(torch, "index_select", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    proj.precompute_rows(emb, pending, 0)
            release.assert_called_once()
