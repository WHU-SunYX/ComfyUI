from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy import memory_management, model_management as mm, model_prefetch as mp, ops, weight_gds


class AimdoCastTest(TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        self.streams = [Mock(), Mock()]
        self.compute = Mock()
        self.enterContext(patch.multiple(mm, NUM_STREAMS=2, STREAMS={self.device: self.streams},
                                         stream_counters={}, _aimdo_cast_high_water={}, AIMDO_CAST_IN_USE=set(),
                                         LARGEST_AIMDO_CASTED_WEIGHT=(None, 0), current_stream=lambda d: self.compute))
        self.enterContext(patch.object(args, "gds_reuse_aimdo_cast", True))
        self.enterContext(patch.object(mp, "MALLOC_GRAPHS", {}))
        self.enterContext(patch.object(mp, "_schedule_gds_block"))
        self.enterContext(patch.object(memory_management, "can_read_weight_group_with_gds", return_value=True))
        self.enterContext(patch.object(ops.comfy_aimdo.model_vbar, "vbar_fault", return_value=None))
        self.enterContext(patch.object(ops.comfy_aimdo.model_vbar, "vbar_signature_compare", return_value=False))
        self.enterContext(patch.object(ops.comfy_aimdo.torch, "aimdo_to_tensor", lambda buf, dev: buf))
        self.data = {s: bytearray(4096) for s in self.streams}
        self.enterContext(patch.object(mm, "get_aimdo_cast_buffer", lambda stream, dev: SimpleNamespace(
            get=lambda n, off: memoryview(self.data[stream])[off:off + n])))
        self.enterContext(patch.object(mm, "cast_to_gathered", self.transfer))
        self.reader = weight_gds._WeightReader("mock.safetensors", None, True, 1)
        self.enterContext(patch.object(weight_gds, "current_reader", return_value=self.reader))

    @staticmethod
    def layer(value):
        weight = SimpleNamespace(value=value, dtype=torch.uint8, shape=(1,), numel=lambda: 1, element_size=lambda: 1)
        layer = SimpleNamespace(_combined_linear=None, _v=object(), _v_signature=None,
                                _pin_state={"fast_disk": True}, weight=weight, bias=None)
        layer.modules = lambda: [layer]
        return layer

    @staticmethod
    def transfer(src, dest, *, r2, **kwargs):
        r2[0] = src[0].value

    def pop(self, queue, block):
        mp.prefetch_queue_pop(queue, self.device, block, gds_block_lookahead=True)

    def test_largest_buffer_reused_after_consumption(self):
        stream = self.streams[1]
        mm.record_aimdo_cast(stream, 4096)
        a, b = [self.layer(11), self.layer(22)], [self.layer(33), self.layer(44)]
        queue = [None, a, b, None]
        self.pop(queue, a)
        self.assertIs(queue[0][0], stream)
        self.assertEqual([m._prefetch["xfer_dest"][0] for m in a], [11, 22])
        self.pop(queue, b)
        self.assertIs(queue[0][0], stream)
        self.assertFalse(any(hasattr(m, "_prefetch") for m in a))
        self.assertEqual([m._prefetch["xfer_dest"][0] for m in b], [33, 44])
        stream.wait_stream.assert_called_with(self.compute)
        self.compute.wait_stream.assert_called_with(stream)
        self.pop(queue, None)
        self.assertFalse(mm.AIMDO_CAST_IN_USE)
        stats = self.reader.block_prefetch
        self.assertEqual((stats.cast_blocks, stats.cast_fits, stats.cast_peak), (2, 2, 2048))

    def test_default_rotation_and_disabled_lookahead(self):
        for enabled in (False, True):
            args.gds_reuse_aimdo_cast = enabled
            self.reader.block_prefetch.disabled = enabled
            a, b = self.layer(3), self.layer(4)
            queue = [None, a, b, None]
            self.pop(queue, a)
            first = queue[0][0]
            self.pop(queue, b)
            self.assertIsNot(first, queue[0][0])
            self.pop(queue, None)
            self.assertFalse(mm.AIMDO_CAST_IN_USE)
            self.assertEqual(self.reader.block_prefetch.cast_blocks, 0)

    def test_nested_cast_and_exception_cleanup(self):
        a, b = self.layer(11), self.layer(22)
        q1, q2 = [None, a, None], [None, b, None]
        self.pop(q1, a)
        self.pop(q2, b)
        self.assertIsNot(q1[0][0], q2[0][0])
        self.assertIsNone(mm.get_aimdo_block_stream(self.device))
        with patch.object(torch, "empty", return_value=bytearray(1024)):
            self.assertIsNone(ops.cast_modules_with_vbar([self.layer(33)], None, self.device, None, True))
        self.assertEqual([m._prefetch["xfer_dest"][0] for m in (a, b)], [11, 22])
        a._prefetch["signature"] = 1
        with patch.object(ops.comfy_aimdo.model_vbar, "vbar_unpin", side_effect=RuntimeError("unpin")):
            with self.assertRaisesRegex(RuntimeError, "unpin"):
                self.pop(q1, None)
        self.assertIs(mm.get_aimdo_block_stream(self.device), self.streams[0])
        self.pop(q2, None)
        self.assertFalse(mm.AIMDO_CAST_IN_USE)

    def test_cancel_before_final_pop(self):
        block = self.layer(11)
        queue = [None, block, None]
        self.pop(queue, block)
        stream = queue[0][0]
        stream.wait_stream.reset_mock()
        with patch.object(mp, "PREFETCH_QUEUES", [queue]), patch.object(mp, "cleanup_malloc_graph"):
            mp.cleanup_prefetch_queues()
        stream.wait_stream.assert_called_once_with(self.compute)
        self.assertFalse(mm.AIMDO_CAST_IN_USE)
        self.assertFalse(hasattr(block, "_prefetch"))


@skipUnless(torch.cuda.is_available(), "requires CUDA")
class AimdoCastCudaTest(TestCase):
    def test_async_consumers_see_their_own_weights(self):
        device = torch.device("cuda", torch.cuda.current_device())
        streams = [mm.new_stream(device), mm.new_stream(device)]
        buf = torch.empty(65536, device=device, dtype=torch.int32)
        with patch.multiple(mm, STREAMS={device: streams}, NUM_STREAMS=2, AIMDO_CAST_IN_USE=set(),
                            _aimdo_cast_high_water={streams[1]: buf.numel() * buf.element_size()}):
            snapshots = []
            for i in range(32):
                stream = mm.get_aimdo_block_stream(device)
                self.assertIs(stream, streams[1])
                with torch.cuda.stream(stream):
                    buf.fill_(i)
                mm.sync_stream(device, stream)
                snapshots.append(buf.clone())
            actual = torch.stack(snapshots).cpu()
            self.assertTrue(torch.equal(actual, torch.arange(32, dtype=actual.dtype)[:, None].expand_as(actual)))
