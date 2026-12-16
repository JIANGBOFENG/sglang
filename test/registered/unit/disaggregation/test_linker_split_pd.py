"""CPU tests for the page boundary and lifetime of a split PD transfer."""

import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.disaggregation.decode import DecodeRequest
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVSender
from sglang.srt.mem_cache.unified_cache.linker_config import parse_linker_load_options
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLinkerSplitPD(unittest.TestCase):
    def setUp(self):
        self.future = Future()
        self.linker = SimpleNamespace(
            cache=SimpleNamespace(page_size=4), cache_linker=Mock()
        )
        self.linker.cache_linker.prefetch.return_value = self.future
        self.req = DecodeRequest(
            req=SimpleNamespace(
                cache_request_handle=7,
                finished_reason=None,
                _pd_split_plan=(7, 4, ("a", "b"), 12),
            ),
            kv_receiver=None,
        )
        self.slots = torch.arange(100, 116)

    def start(self, local=4):
        return UnifiedCacheLinkerWrapper.start_split_read(
            self.linker, self.req, self.slots, local, 20
        )

    def test_split_and_hold(self):
        self.assertEqual(self.start(), 12)
        transfer = self.req.pd_split_transfer
        self.assertEqual(transfer.keys, ["a", "b"])
        self.assertEqual(transfer.device_indices.tolist(), list(range(100, 108)))
        self.assertFalse(self.req.poll_pool_read())
        self.assertIs(self.req.pd_split_transfer, transfer)
        self.future.set_result(True)
        self.assertTrue(self.req.poll_pool_read())
        self.assertFalse(self.req.pd_split_failed)
        self.assertIsNone(self.req.pd_split_transfer)

    def test_stale_match(self):
        self.assertEqual(self.start(8), 8)
        self.linker.cache_linker.prefetch.assert_not_called()

    def test_rejected_read_falls_back_before_publish(self):
        self.linker.cache_linker.prefetch.return_value = None
        self.assertEqual(self.start(), 4)
        self.assertIsNone(self.req.pd_split_future)

    def test_failed_read_after_publish(self):
        self.assertEqual(self.start(), 12)
        self.future.set_result(False)
        self.assertTrue(self.req.poll_pool_read())
        self.assertTrue(self.req.pd_split_failed)

    def test_cancelled_read(self):
        self.start()
        self.future.cancel()
        self.assertTrue(self.req.poll_pool_read())
        self.assertTrue(self.req.pd_split_failed)

    def test_sender_skips_local_and_pool_pages(self):
        sender = Mock()
        sender.kv_mgr.kv_args = SimpleNamespace(page_size=4, state_types=[])
        sender.kv_mgr.transfer_infos = {1: {0: SimpleNamespace(decode_prefix_len=12)}}
        sender._prepare_send_indices.return_value = ([3, 4], slice(0, 2), True, False)
        chunk = SimpleNamespace(
            room=1,
            num_kv_tokens=20,
            prefill_kv_indices=list(range(5)),
            state_indices=[],
            prefill_aux_index=0,
        )
        with self.assertRaises(ValueError):
            MooncakeKVSender.resolve_parked_send(sender, chunk, 11)
        MooncakeKVSender.resolve_parked_send(sender, chunk, self.start())
        sender._prepare_send_indices.assert_called_once_with([3, 4], [])
        self.assertEqual(chunk.num_kv_tokens, 8)

    def test_options(self):
        config = dict(
            load_mode="prefetch", prefetch_async_lookup=True, decode_prefetch=True
        )
        for share in (0, 50, 100):
            *_, backend = parse_linker_load_options(
                dict(config, decode_pool_share=share)
            )
            self.assertEqual(backend, {})
        for share in (-1, True, 51, "50"):
            with self.assertRaises(ValueError):
                parse_linker_load_options(dict(config, decode_pool_share=share))
        with self.assertRaises(ValueError):
            parse_linker_load_options(dict(config, prefetch_async_lookup=False))
