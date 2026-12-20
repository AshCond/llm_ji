"""Provider-patch, notifier and plugin-entry tests."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import astrbot_stubs  # noqa: E402  (installs AstrBot stubs first)

from astrbot.core.db.chat_usage_writer import ChatUsageWriter  # noqa: E402
from astrbot.core.provider.provider import Provider  # noqa: E402
from astrbot.core.provider.register import provider_cls_map  # noqa: E402
from astrbot.core.utils.plugin_scope import current_plugin_id  # noqa: E402

from astrbot_plugin_llm_budget_guard.core.guard import (  # noqa: E402
    BudgetGuard,
    LLMBudgetBlocked,
)
from astrbot_plugin_llm_budget_guard.core.notifier import AdminNotifier  # noqa: E402
from astrbot_plugin_llm_budget_guard.core.provider_patch import ProviderPatcher  # noqa: E402
from astrbot_plugin_llm_budget_guard.core.settings import GuardConfig  # noqa: E402

TZ = timezone.utc


class Clock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def __call__(self) -> datetime:
        return self.value

    def advance(self, **kwargs) -> None:
        self.value = self.value + timedelta(**kwargs)


def make_guard(tmp: str, **overrides) -> BudgetGuard:
    base = {
        "timezone": "UTC",
        "timezone_obj": TZ,
        "daily_token_limit": 1000,
        "modes": ("daily_budget", "error_guard"),
        "error_codes": (400, 402, 403, 429),
        "manual_pause_hours": 1,
    }
    base.update(overrides)
    return BudgetGuard(
        GuardConfig(**base),
        Path(tmp) / "state.json",
        now_fn=Clock(datetime(2026, 12, 20, 12, 0, tzinfo=TZ)),
    )


class Usage:
    def __init__(self, input_other=0, input_cached=0, output=0):
        self.input_other = input_other
        self.input_cached = input_cached
        self.output = output

    @property
    def total(self):
        return self.input_other + self.input_cached + self.output


class FakeError(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.status_code = code


class FakeProvider(Provider):
    calls = 0

    async def text_chat(self, *args, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            role="assistant", completion_text="ok", usage=Usage(4, 3, 5)
        )

    async def text_chat_stream(self, *args, **kwargs):
        yield SimpleNamespace(
            role="assistant", is_chunk=True, usage=Usage(1, 0, 1)
        )
        yield SimpleNamespace(
            role="assistant",
            is_chunk=False,
            usage=Usage(4, 3, 5),
            completion_text="done",
        )


class RecordingProvider(Provider):
    calls = 0

    async def text_chat(self, *args, **kwargs):
        self.calls += 1
        record = SimpleNamespace(
            token_input_other=4,
            token_input_cached=3,
            token_output=5,
            created_at=datetime(2026, 12, 20, 12, 0, tzinfo=TZ),
            plugin_id=None,
        )
        ChatUsageWriter().enqueue(record)
        return SimpleNamespace(
            role="assistant", completion_text="ok", usage=Usage(4, 3, 5)
        )


class ErrorProvider(Provider):
    calls = 0

    async def text_chat(self, *args, **kwargs):
        self.calls += 1
        raise FakeError(402, "Error code: 402 - insufficient quota")


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock(datetime(2026, 12, 20, 12, 0, tzinfo=TZ))
        self.guard = BudgetGuard(
            GuardConfig(
                timezone="UTC",
                timezone_obj=TZ,
                daily_token_limit=1000,
                modes=("daily_budget", "error_guard"),
                error_codes=(400, 402, 403, 429),
            ),
            Path(self.tmp.name) / "state.json",
            now_fn=self.clock,
        )
        self.triggers = []
        self.patcher = ProviderPatcher(
            self.guard, on_error_trigger=self.triggers.append
        )
        provider_cls_map["fake"] = SimpleNamespace(cls_type=FakeProvider)
        provider_cls_map["recording"] = SimpleNamespace(cls_type=RecordingProvider)
        provider_cls_map["error"] = SimpleNamespace(cls_type=ErrorProvider)
        self.original_fake = FakeProvider.text_chat
        self.original_stream = FakeProvider.text_chat_stream
        self.original_enqueue = ChatUsageWriter.enqueue
        self.patcher.install()

    def tearDown(self):
        self.patcher.uninstall()
        if FakeProvider.text_chat is not self.original_fake:
            FakeProvider.text_chat = self.original_fake
        if FakeProvider.text_chat_stream is not self.original_stream:
            FakeProvider.text_chat_stream = self.original_stream
        if ChatUsageWriter.enqueue is not self.original_enqueue:
            ChatUsageWriter.enqueue = self.original_enqueue

    async def test_provider_call_records_fallback_usage(self):
        provider = FakeProvider()
        response = await provider.text_chat()
        self.assertEqual(response.completion_text, "ok")
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.guard.snapshot()["daily_used"], 12)

    async def test_recording_provider_does_not_double_count(self):
        provider = RecordingProvider()
        await provider.text_chat()
        self.assertEqual(self.guard.snapshot()["daily_used"], 12)

    async def test_stream_records_final_usage_once(self):
        provider = FakeProvider()
        chunks = []
        async for chunk in provider.text_chat_stream():
            chunks.append(chunk)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(self.guard.snapshot()["daily_used"], 12)

    async def test_blocked_call_does_not_reach_provider(self):
        self.guard.record_usage(
            1000, created_at=self.clock.value, now=self.clock.value
        )
        provider = FakeProvider()
        with self.assertRaises(LLMBudgetBlocked):
            await provider.text_chat()
        self.assertEqual(provider.calls, 0)
        self.assertEqual(self.guard.snapshot()["blocked_count"], 1)

    async def test_error_breaker_retriggers_and_success_clears(self):
        provider = ErrorProvider()
        with self.assertRaises(FakeError):
            await provider.text_chat()
        self.assertEqual(len(self.triggers), 1)
        self.assertEqual(self.triggers[0].code, 402)
        with self.assertRaises(LLMBudgetBlocked):
            await FakeProvider().text_chat()
        self.clock.advance(minutes=30)
        await FakeProvider().text_chat()
        self.assertFalse(self.guard.snapshot()["error_tripped"])

    async def test_usage_writer_records_without_wrapper(self):
        record = SimpleNamespace(
            token_input_other=10,
            token_input_cached=0,
            token_output=5,
            created_at=self.clock.value,
            plugin_id="author/astrbot_plugin_test",
        )
        ChatUsageWriter().enqueue(record)
        snap = self.guard.snapshot()
        self.assertEqual(snap["daily_used"], 15)
        self.assertEqual(snap["source_usage"].get("astrbot_plugin_test"), 15)

    async def test_hot_reload_rewraps_without_duplicate_wrapper(self):
        guard2 = BudgetGuard(
            GuardConfig(
                timezone="UTC",
                timezone_obj=TZ,
                daily_token_limit=1000,
                modes=("daily_budget", "error_guard"),
            ),
            Path(self.tmp.name) / "state2.json",
            now_fn=self.clock,
        )
        patcher2 = ProviderPatcher(guard2)
        patcher2.install()
        try:
            holder = getattr(FakeProvider.text_chat, "_llm_budget_guard_holder")
            self.assertIs(holder["patcher"], patcher2)
            self.patcher.uninstall()
            self.assertIs(
                getattr(FakeProvider.text_chat, "_llm_budget_guard_holder")["patcher"],
                patcher2,
            )
            await FakeProvider().text_chat()
            self.assertEqual(guard2.snapshot()["daily_used"], 12)
        finally:
            patcher2.uninstall()
        self.assertIs(FakeProvider.text_chat, self.original_fake)

    async def test_late_provider_class_is_picked_up_by_scan(self):
        class LateProvider(Provider):
            calls = 0

            async def text_chat(self, *args, **kwargs):
                self.calls += 1
                return SimpleNamespace(
                    role="assistant", completion_text="late", usage=Usage(1, 0, 1)
                )

        self.patcher.scan()
        provider = LateProvider()
        await provider.text_chat()
        self.assertEqual(provider.calls, 1)
        self.assertTrue(hasattr(LateProvider.text_chat, "_llm_budget_guard_original"))

    async def test_covered_instances_counts_guarded_chat_instances(self):
        manager = SimpleNamespace(
            provider_insts=[FakeProvider(), FakeProvider(), object()]
        )
        self.assertEqual(self.patcher.covered_instances(manager), 2)
        self.assertEqual(self.patcher.covered_instances(None), 0)

    async def test_source_limit_uses_current_plugin_context(self):
        self.guard.config.source_limits = (
            type("L", (), {"source": "astrbot_plugin_test", "daily_tokens": 12})(),
        )
        self.guard.record_usage(
            12,
            source_key="astrbot_plugin_test",
            created_at=self.clock.value,
            now=self.clock.value,
        )
        token = current_plugin_id.set("author/astrbot_plugin_test")
        try:
            with self.assertRaises(LLMBudgetBlocked):
                await FakeProvider().text_chat()
        finally:
            current_plugin_id.reset(token)


class Platform:
    def __init__(self, pid, name="aiocqhttp", status="running", support=True):
        self._meta = SimpleNamespace(
            id=pid, name=name, support_proactive_message=support
        )
        self.status = SimpleNamespace(value=status)

    def meta(self):
        return self._meta


class FakeContext:
    def __init__(self, admins, platforms, results):
        self.admins = admins
        self.platform_manager = SimpleNamespace(platform_insts=platforms)
        self.results = results
        self.sent = []

    def get_config(self):
        return {"admins_id": self.admins}

    async def send_message(self, target, chain):
        self.sent.append(target)
        result = self.results.get(target, False)
        if isinstance(result, Exception):
            raise result
        return result


class NotifierTests(unittest.IsolatedAsyncioTestCase):
    async def test_current_session_success_does_not_switch(self):
        ctx = FakeContext(["123"], [Platform("bot1")], {"umo1": True})
        notifier = AdminNotifier(ctx)
        result = await notifier.notify("hello", current_umo="umo1", current_platform_id="bot1", current_platform_name="aiocqhttp")
        self.assertTrue(result.success)
        self.assertEqual(ctx.sent, ["umo1"])

    async def test_switches_up_to_three_bots_and_finds_working_one(self):
        platforms = [Platform("bot1")] + [Platform(f"bot{i}") for i in range(2, 6)]
        results = {
            "umo1": False,
            "bot1:FriendMessage:123": False,
            "bot2:FriendMessage:123": False,
            "bot3:FriendMessage:123": True,
        }
        ctx = FakeContext(["123"], platforms, results)
        notifier = AdminNotifier(ctx)
        result = await notifier.notify("hello", current_umo="umo1", current_platform_id="bot1", current_platform_name="aiocqhttp", max_alternatives=3)
        self.assertTrue(result.success)
        self.assertIn("bot3:FriendMessage:123", ctx.sent)
        self.assertNotIn("bot4:FriendMessage:123", ctx.sent)

    async def test_all_fail_logs_red_critical(self):
        platforms = [Platform("bot1")] + [Platform(f"bot{i}") for i in range(2, 6)]
        ctx = FakeContext(["123"], platforms, {})
        logger = mock.Mock()
        notifier = AdminNotifier(ctx, logger=logger, max_alternatives=3)
        result = await notifier.notify("hello", current_umo="umo1", current_platform_id="bot1", current_platform_name="aiocqhttp")
        self.assertFalse(result.success)
        logger.critical.assert_called_once()
        self.assertIn("红色告警", logger.critical.call_args[0][0])
        self.assertNotIn("bot5:FriendMessage:123", ctx.sent)

    async def test_skips_stopped_and_other_adapter_platforms(self):
        platforms = [
            Platform("bot1"),
            Platform("bot2", status="stopped"),
            Platform("bot3", name="webchat"),
            Platform("bot4", name="aiocqhttp"),
        ]
        ctx = FakeContext(["123"], platforms, {"bot4:FriendMessage:123": True})
        notifier = AdminNotifier(ctx)
        result = await notifier.notify("hello", current_umo="umo1", current_platform_id="bot1", current_platform_name="aiocqhttp")
        self.assertTrue(result.success)
        self.assertIn("bot4:FriendMessage:123", ctx.sent)
        self.assertNotIn("bot2:FriendMessage:123", ctx.sent)
        self.assertNotIn("bot3:FriendMessage:123", ctx.sent)

    async def test_no_targets_logs_red(self):
        ctx = FakeContext([], [], {})
        logger = mock.Mock()
        notifier = AdminNotifier(ctx, logger=logger)
        result = await notifier.notify("hello")
        self.assertFalse(result.success)
        logger.critical.assert_called_once()

    async def test_unknown_adapter_never_broadcasts_to_other_platforms(self):
        platforms = [Platform("bot1"), Platform("bot2", name="webchat")]
        ctx = FakeContext(["123"], platforms, {})
        logger = mock.Mock()
        notifier = AdminNotifier(ctx, logger=logger)
        result = await notifier.notify("hello")
        self.assertFalse(result.success)
        self.assertEqual(ctx.sent, [])
        logger.critical.assert_called_once()


class MainTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from astrbot.api.star import StarTools
        from astrbot_plugin_llm_budget_guard.main import LLMBudgetGuardPlugin

        self.tmp = tempfile.TemporaryDirectory()
        StarTools.data_root = self.tmp.name
        self.plugin_cls = LLMBudgetGuardPlugin
        self.context = FakeContext(["3881756548"], [], {})
        self.context.get_db = lambda: (_ for _ in ()).throw(RuntimeError("db unavailable"))
        self.config = {
            "总开关与模式": {"enabled": True, "modes": ["daily_budget", "error_guard"]},
            "每日预算": {
                "daily_token_limit": 1000,
                "daily_reset_time": "00:00",
                "timezone": "Asia/Shanghai",
            },
            "报错熔断": {"error_pause_minutes": 30, "error_notify": False},
        }

    async def asyncTearDown(self):
        if getattr(self, "plugin", None) is not None:
            await self.plugin.terminate()
        self.tmp.cleanup()

    async def test_initialize_status_and_command(self):
        self.plugin = self.plugin_cls(self.context, self.config)
        await self.plugin.initialize()
        text = await self.plugin._build_status_text()
        self.assertIn("LLM 预算守卫", text)
        self.assertIn("模式：每日预算、报错熔断", text)
        self.assertIn("今日：0 / 1,000 tokens", text)
        self.assertIn("数据库不可用", text)
        self.assertIn("已挂载", text)

        event = SimpleNamespace(
            stopped=False,
            unified_msg_origin="test:GroupMessage:1",
            stop_event=lambda: setattr(event, "stopped", True),
            plain_result=lambda text: {"text": text},
        )
        agen = self.plugin.view_limits(event)
        result = await agen.__anext__()
        self.assertTrue(event.stopped)
        self.assertIn("LLM 预算守卫", result["text"])

    async def test_llm_request_hook_blocks_with_message(self):
        self.plugin = self.plugin_cls(self.context, self.config)
        await self.plugin.initialize()
        self.plugin.guard.record_usage(
            1000,
            created_at=self.plugin.guard.now(),
            now=self.plugin.guard.now(),
        )

        class Event:
            def __init__(self):
                self.stopped = False
                self.results = []
                self.unified_msg_origin = "test:GroupMessage:1"

            def stop_event(self):
                self.stopped = True

            def set_result(self, result):
                self.results.append(result)

            def plain_result(self, text):
                return {"text": text}

        event = Event()
        await self.plugin._on_llm_request(event, object())
        self.assertTrue(event.stopped)
        self.assertTrue(event.results)
        self.assertIn("每日预算已用完", event.results[0]["text"])

    async def test_error_notice_text(self):
        self.plugin = self.plugin_cls(self.context, self.config)
        await self.plugin.initialize()
        trigger = self.plugin.guard.on_provider_error(FakeError(402, "402 insufficient quota"))
        self.assertIsNotNone(trigger)
        text = self.plugin._render_error_notice(trigger)
        self.assertIn("402", text)
        self.assertIn("30 分钟", text)
        self.assertIn("报错熔断", text)


if __name__ == "__main__":
    unittest.main()
