"""Exercise the optional frozen-weight schedule without CUDA or model loading."""
import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from rs_moss.budget import MiB, ROW_BYTES
from rs_moss.residency import plan, Residency
from summarize import load
from verify_residency import verify_schedule


class Planning(unittest.TestCase):
    def test_host_prefix_and_spare(self):
        stream = [n for n in range(42) if n not in (10, 31)]
        block = 216 * MiB
        for host in range(43):
            for slots in (0, 1, 2, 14, 20):
                size = block * slots
                p = plan(stream, 2, host, size, block, 768 * MiB + block, 13, 2)
                self.assertEqual(p.stay, p.carry[:1])
                self.assertLessEqual(len(p.carry), min(13, max(slots-1, 0)))
                for k in p.carry:
                    j = stream.index(k)
                    self.assertTrue(2 <= j < len(stream)-2)
                    self.assertLess(stream[j+2], host)
        self.assertEqual(len(plan(stream, 2, 21, 21*32414*ROW_BYTES,
                                  block, 0, 13, 2).carry), 13)

    def test_reject_bad_plan(self):
        for stream, slots, wanted, keep in (([0, 1, 1], 2, 3, 0), ([1, 0], 2, 1, 0),
                                            (range(4), 3, 2, 1), (range(4), 2, 1, 2)):
            with self.assertRaises(ValueError):
                plan(stream, slots, 4, 4096, 128, 0, wanted, keep)

    def test_bad_trace(self):
        ref = load('stay_base0')
        for key, value in [('incoming', 0), ('saved_bytes', 1), ('fills', 12), ('skipped', 1),
                           ('hits_forward', []), ('hits_backward', [2, 3])]:
            trial = load('stay_trial0')
            trial['steps'][1]['transfer']['residency'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_schedule(ref, trial, True)


class FakeRing(unittest.TestCase):
    """Model the offloader submit/bind order and a two-slot walk in both directions."""
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.main = Mock()
        stack.enter_context(patch('torch.cuda.current_stream', return_value=self.main))
        self.allocated = stack.enter_context(patch('torch.cuda.memory_allocated', return_value=0))
        stack.enter_context(patch('torch.cuda.max_memory_allocated', return_value=1024*MiB))
        stack.enter_context(patch('builtins.print'))
        off = type('LoRAStreamOffloader', (), {})()
        self.off = off
        off.S, off.B = 8, 2
        off.device, off.forward_only, off.supports_backward = 'cpu', False, True
        off.stream_idx = list(range(off.S))
        off.rank = {i:i for i in off.stream_idx}
        off.ring_flat = [torch.empty(128, dtype=torch.uint8) for _ in range(2)]
        off.ring_param = [[x] for x in off.ring_flat]
        off.in_slot, off._layout = [0,1], None
        off.cpu_master = {k: [torch.full((128,), k, dtype=torch.uint8)] for k in off.stream_idx}
        off._flat_views = lambda flat, master, layout: [flat.view_as(master[0])]
        off._jobs = lambda key: [(None, None, True)]
        off._bind = Mock()
        cache = {k:(NS(stored=88),v[0],v[0]._version) for k,v in off.cpu_master.items()}
        events = {}
        engine = NS(_events=events, wait=events.get)

        def transfer(key, dst, src, gate):
            dst.copy_(src)
            events[key] = object()

        self.weights = NS(off=off, cache=cache, enabled=True, engine=engine,
                          row={}, transfer=Mock(side_effect=transfer))
        self.r = Residency(self.weights, 2, 1)
        self.pages = NS(main=self.main, gpu=4, size=ROW_BYTES, host_blocks=8, workspace=22,
                        hits={'verified_1': 2})

    def begin(self, capacity=2048*MiB):
        self.r.begin(self.pages, capacity, capacity)

    def move(self, key):
        slot = key % 2
        self.r.submit(key, self.off.ring_flat[slot], self.weights.cache[key][1], object())
        self.off.in_slot[slot] = key
        self.assertTrue(torch.equal(self.off.ring_param[slot][0], self.off.cpu_master[key][0]))

    def cycle(self):
        for key in (*range(2,8), *range(5,-1,-1)):
            self.move(key)
        self.r.finish()
        return self.r.stats

    def test_rebind_without_copy(self):
        self.begin()
        self.assertEqual(self.cycle()['fills'], 2)
        self.assertEqual(self.r.take_back(), 256)
        flat, params, ready = self.r.cache[2]
        self.begin()
        self.weights.transfer.reset_mock()
        self.move(2)
        self.weights.transfer.assert_not_called()
        self.assertIs(self.off.ring_flat[0], flat)
        self.assertIs(self.off.ring_param[0], params)
        self.assertIs(self.weights.engine.wait(2), ready)
        for key in (*range(3,8), *range(5,-1,-1)):
            self.move(key)
        self.r.finish()
        self.assertEqual(self.r.stats['hits_forward'], [2,3])
        self.assertEqual(self.r.stats['hits_backward'], [2])
        self.assertEqual(self.r.stats['saved_bytes'], 264)
        self.assertEqual(self.weights.transfer.call_count, 9)

    def test_bucket_growth_and_decreased_capacity(self):
        self.begin()
        self.cycle()
        self.pages.size *= 16384
        self.pages.hits['verified_16384'] = 2
        self.begin()
        self.assertEqual(self.r.plan.stay, ())
        self.cycle()
        self.pages.gpu = 0
        self.begin()
        self.assertFalse(self.r.cache)
        self.assertEqual(self.cycle()['saved_bytes'], 0)

    def test_probe_budget(self):
        self.pages.hits.clear()
        self.begin()
        self.assertEqual(self.r.plan.carry, ())
        self.assertEqual(self.cycle()['saved_bytes'], 0)

    def test_stale_master(self):
        self.begin()
        self.cycle()
        self.begin()
        self.off.cpu_master[2][0].zero_()
        with self.assertRaisesRegex(RuntimeError, "frozen master"):
            self.move(2)

    def test_mutation_via_independent_parameter_counter(self):
        src = self.off.cpu_master[2][0]
        p = torch.nn.Parameter(torch.empty_like(src), requires_grad=False)
        p.data = src.view_as(src)
        self.off.cpu_master[2] = [p]
        self.r = Residency(self.weights, 2, 1)
        self.begin()
        self.cycle()
        version = src._version
        p.zero_()
        self.assertEqual(src._version, version)
        self.assertFalse(src.any())
        with self.assertRaisesRegex(RuntimeError, "frozen master"):
            self.begin()

    def test_replaced_master_storage(self):
        self.begin()
        self.cycle()
        src = self.off.cpu_master[2][0]
        src.data = src.clone()
        with self.assertRaisesRegex(RuntimeError, "frozen master"):
            self.begin()

    def test_no_capacity_or_allocator_oom(self):
        self.begin()
        self.allocated.return_value = self.r.capacity
        self.assertEqual(self.cycle()['skipped'], 2)
        self.allocated.return_value = 0
        self.begin()
        with patch.object(self.r, 'allocate', side_effect=torch.cuda.OutOfMemoryError):
            self.assertEqual(self.cycle()['skipped'], 3)
        self.assertEqual(self.r.take_back(), 0)

    def test_partial_forward_cleanup(self):
        self.begin()
        self.cycle()
        self.begin()
        self.move(2)
        with self.assertRaises(RuntimeError):
            self.r.take_back()
        with self.assertRaises(RuntimeError):
            self.r.finish()
        self.r.close()
        self.off._bind.assert_called_once_with(2, self.off.cpu_master[2])
        self.assertIsNone(self.off.in_slot[0])
        self.assertIs(self.off.ring_flat[0], self.r.original[0][0])
        self.assertIs(self.off.ring_param[0], self.r.original[0][1])
        self.assertFalse(self.r.cache)
