"""Core budget/guard tests (configuration, modes, timing, error breaker)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from llm_ji.core.guard import (  # noqa: E402
    BudgetGuard,
    BlockReason,
    LLMBudgetBlocked,
    active_time_segment,
    classify_error,
)
from llm_ji.core.settings import (  # noqa: E402
    GuardConfig,
    SourceLimit,
    normalize_source_key,
    parse_time_segments,
)

TZ = ZoneInfo("Asia/Shanghai")


def local_dt(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=TZ)


class Clock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def __call__(self) -> datetime:
        return self.value

    def advance(self, **kwargs) -> None:
        self.value = self.value + timedelta(**kwargs)


class FakeError(Exception):
    def __init__(self, status_code=None, text="boom"):
        super().__init__(text)
        self.status_code = status_code


def make_config(**overrides) -> GuardConfig:
    base = {
        "timezone": "Asia/Shanghai",
        "timezone_obj": TZ,
        "daily_token_limit": 1000,
        "modes": ("daily_budget",),
        "error_codes": (400, 402, 403, 429),
    }
    base.update(overrides)
    return GuardConfig(**base)


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        cfg = GuardConfig.from_raw({})
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.modes, ("daily_budget", "error_guard"))
        self.assertEqual(cfg.daily_token_limit, 40_000_000)
        self.assertEqual(cfg.daily_reset_time, "00:00")
        self.assertEqual(cfg.timezone, "auto")
        self.assertEqual(cfg.saving_threshold_percent, 80)
        self.assertEqual(cfg.saving_pause_hours, 6)
        self.assertEqual(cfg.manual_pause_hours, 1)
        self.assertEqual(cfg.error_pause_minutes, 30)
        self.assertEqual(cfg.error_codes, (400, 402, 403, 429))
        self.assertEqual(cfg.modes, ("daily_budget", "error_guard"))

    def test_grouped_config_parsing(self):
        raw = {
            "总开关与模式": {
                "enabled": False,
                "modes": ["manual_pause", "resource_saving", "daily_budget", "error_guard"],
            },
            "每日预算": {
                "daily_token_limit": "5000",
                "daily_reset_time": "6:30",
                "timezone": "UTC",
            },
            "资源节省": {
                "saving_threshold_percent": 75,
                "saving_pause_hours": 3,
                "saving_time_segments": "23:00-07:00，12:00-13:30; 10:00-10:00",
            },
            "临时停用": {"manual_pause_hours": 2},
            "按来源限额（可选）": {
                "source_limits": [
                    {"source": "author/astrbot_plugin_x", "daily_tokens": 1200},
                    {"source": "main", "daily_tokens": "800"},
                    {"source": "", "daily_tokens": 1},
                ]
            },
            "报错熔断": {
                "error_pause_minutes": 45,
                "error_codes": [402, "429", 999],
            },
        }
        cfg = GuardConfig.from_raw(raw)
        self.assertFalse(cfg.enabled)
        self.assertEqual(
            cfg.modes,
            ("manual_pause", "resource_saving", "daily_budget", "error_guard"),
        )
        self.assertEqual(cfg.daily_token_limit, 5000)
        self.assertEqual(cfg.daily_reset_time, "06:30")
        self.assertEqual(cfg.timezone, "UTC")
        self.assertEqual(cfg.parsed_time_segments, ((1380, 420), (720, 810)))
        self.assertEqual(cfg.manual_pause_hours, 2)
        self.assertEqual(cfg.source_limit_map, {"astrbot_plugin_x": 1200, "main": 800})
        self.assertEqual(cfg.error_pause_minutes, 45)
        self.assertEqual(cfg.error_codes, (402, 429))
        self.assertTrue(cfg.warnings)

    def test_invalid_values_fall_back_with_warnings(self):
        raw = {
            "总开关与模式": {"modes": ["bad_mode"]},
            "每日预算": {
                "daily_token_limit": -1,
                "daily_reset_time": "25:00",
                "timezone": "Not/AZone",
            },
            "资源节省": {
                "saving_threshold_percent": 0,
                "saving_pause_hours": 999,
                "saving_time_segments": "bad",
            },
            "临时停用": {"manual_pause_hours": 0},
            "报错熔断": {"error_pause_minutes": 0, "error_codes": ["x", 999]},
        }
        cfg = GuardConfig.from_raw(raw)
        self.assertEqual(cfg.modes, ())
        self.assertEqual(cfg.daily_token_limit, 40_000_000)
        self.assertEqual(cfg.daily_reset_time, "00:00")
        self.assertEqual(cfg.timezone, "auto")
        self.assertEqual(cfg.saving_threshold_percent, 80)
        self.assertEqual(cfg.saving_pause_hours, 6)
        self.assertEqual(cfg.parsed_time_segments, ())
        self.assertEqual(cfg.manual_pause_hours, 1)
        self.assertEqual(cfg.error_pause_minutes, 30)
        self.assertEqual(cfg.error_codes, ())
        self.assertGreaterEqual(len(cfg.warnings), 7)

    def test_flat_fallback_and_source_normalization(self):
        cfg = GuardConfig.from_raw({"enabled": False, "daily_token_limit": 123})
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.daily_token_limit, 123)
        self.assertEqual(normalize_source_key(None), "main")
        self.assertEqual(normalize_source_key("author/astrbot_plugin_x"), "astrbot_plugin_x")
        self.assertEqual(normalize_source_key("主程序"), "main")

    def test_time_segment_parser(self):
        self.assertEqual(parse_time_segments("23:00-07:00, 12:00-13:30"), ((1380, 420), (720, 810)))
        self.assertEqual(parse_time_segments(""), ())
        warnings: list[str] = []
        self.assertEqual(parse_time_segments("10:00-10:00, bad", warnings), ())
        self.assertEqual(len(warnings), 2)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock(local_dt(20, 21, 0))
        self.state_path = Path(self.tmp.name) / "state.json"

    def make_guard(self, **overrides) -> BudgetGuard:
        return BudgetGuard(
            make_config(**overrides),
            self.state_path,
            now_fn=self.clock,
        )

    def test_period_uses_configured_reset_time(self):
        guard = self.make_guard(daily_reset_time="06:00")
        before = guard.period_for(local_dt(20, 5, 0))
        self.assertEqual(before.start_local, local_dt(19, 6, 0))
        self.assertEqual(before.next_reset_local, local_dt(20, 6, 0))
        at = guard.period_for(local_dt(20, 6, 0))
        self.assertEqual(at.start_local, local_dt(20, 6, 0))
        self.assertEqual(at.next_reset_local, local_dt(21, 6, 0))

    def test_daily_budget_blocks_and_resets(self):
        guard = self.make_guard()
        now = self.clock.value
        guard.record_usage(600, created_at=now, now=now)
        self.assertIsNone(guard.before_call("main", now))
        guard.record_usage(400, created_at=now, now=now)
        with self.assertRaises(LLMBudgetBlocked) as ctx:
            guard.before_call("main", now)
        self.assertEqual(ctx.exception.block.code, "daily_budget")
        self.assertEqual(guard.snapshot(now)["blocked_count"], 1)
        self.clock.advance(days=1)
        self.assertIsNone(guard.before_call("main", self.clock.value))
        self.assertEqual(guard.snapshot(self.clock.value)["daily_used"], 0)

    def test_manual_pause_arms_once_and_recovers(self):
        guard = self.make_guard(modes=("manual_pause",), manual_pause_hours=1)
        self.assertEqual(guard.check_blocks("main", self.clock.value)[0].code, "manual_pause")
        self.clock.advance(minutes=59)
        self.assertTrue(guard.check_blocks("main", self.clock.value))
        self.clock.advance(minutes=1)
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])
        self.clock.advance(minutes=5)
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])

        guard.config.manual_pause_hours = 2
        self.assertEqual(guard.check_blocks("main", self.clock.value)[0].code, "manual_pause")
        guard.config.modes = ()
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])
        guard.config.modes = ("manual_pause",)
        self.assertEqual(guard.check_blocks("main", self.clock.value)[0].code, "manual_pause")

    def test_resource_saving_threshold_triggers_once_per_period(self):
        guard = self.make_guard(
            modes=("resource_saving",),
            daily_token_limit=1000,
            saving_threshold_percent=80,
            saving_pause_hours=2,
        )
        now = self.clock.value
        guard.record_usage(799, created_at=now, now=now)
        self.assertEqual(guard.check_blocks("main", now), [])
        guard.record_usage(1, created_at=now, now=now)
        block = guard.check_blocks("main", now)[0]
        self.assertEqual(block.code, "saving_threshold")
        self.assertEqual(block.resume_at, now + timedelta(hours=2))
        self.clock.advance(hours=2)
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])
        guard.record_usage(100, created_at=self.clock.value, now=self.clock.value)
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])

    def test_time_segments_cross_midnight_and_multiple(self):
        guard = self.make_guard(
            modes=("resource_saving",),
            daily_token_limit=1_000_000,
            saving_threshold_percent=100,
            parsed_time_segments=((1380, 420), (720, 810)),
        )
        block = guard.check_blocks("main", local_dt(20, 23, 30))[0]
        self.assertEqual(block.code, "saving_segment")
        self.assertEqual(block.resume_at, local_dt(21, 7, 0))
        self.assertTrue(guard.check_blocks("main", local_dt(21, 6, 59)))
        self.assertEqual(guard.check_blocks("main", local_dt(21, 7, 0)), [])
        self.assertEqual(guard.check_blocks("main", local_dt(21, 12, 0))[0].code, "saving_segment")
        self.assertEqual(guard.check_blocks("main", local_dt(21, 13, 30)), [])

    def test_source_limits_only_block_matching_source(self):
        guard = self.make_guard(
            daily_token_limit=10_000,
            block_plugin_calls=True,
            source_limits=(
                SourceLimit("astrbot_plugin_x", 100),
                SourceLimit("main", 500),
            ),
        )
        now = self.clock.value
        guard.record_usage(100, source_key="author/astrbot_plugin_x", created_at=now, now=now)
        block = guard.check_blocks("astrbot_plugin_x", now)[0]
        self.assertEqual(block.code, "source_limit")
        self.assertEqual(guard.check_blocks("main", now), [])
        guard.record_usage(500, source_key="main", created_at=now, now=now)
        self.assertEqual(guard.check_blocks("main", now)[0].code, "source_limit")
        self.assertEqual(guard.check_blocks("other", now), [])
        self.clock.advance(days=1)
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])
        self.assertEqual(guard.check_blocks("astrbot_plugin_x", self.clock.value), [])

    def test_plugin_calls_allowed_by_default(self):
        guard = self.make_guard(daily_token_limit=10, modes=("daily_budget",))
        now = self.clock.value
        guard.record_usage(10, source_key="main", created_at=now, now=now)
        self.assertEqual(guard.check_blocks("main", now)[0].code, "daily_budget")
        self.assertEqual(guard.check_blocks("astrbot_plugin_x", now), [])

    def test_error_guard_isolated_per_provider(self):
        guard = self.make_guard(modes=("error_guard",), error_pause_minutes=30)
        now = self.clock.value
        trigger = guard.on_provider_error(
            FakeError(402, "insufficient quota"), now, provider_key="provider-a"
        )
        self.assertIsNotNone(trigger)
        self.assertEqual(
            guard.check_blocks("main", now, provider_key="provider-a")[0].code,
            "error_guard",
        )
        self.assertEqual(
            guard.check_blocks("main", now, provider_key="provider-b"), []
        )
        self.assertTrue(guard.on_provider_success(now, provider_key="provider-a"))
        self.assertEqual(
            guard.check_blocks("main", now, provider_key="provider-a"), []
        )

    def test_error_guard_half_open_retriggers_until_success(self):
        guard = self.make_guard(modes=("error_guard",), error_pause_minutes=30)
        now = self.clock.value
        trigger = guard.on_provider_error(FakeError(402, "Error code: 402 - insufficient quota"), now)
        self.assertIsNotNone(trigger)
        self.assertEqual(trigger.code, 402)
        self.assertEqual(guard.check_blocks("main", now)[0].code, "error_guard")
        # A concurrent failure while already open must not extend or re-notify.
        self.assertIsNone(guard.on_provider_error(FakeError(402, "402"), now))
        self.assertEqual(guard.snapshot(now)["error_trip_count"], 1)
        self.clock.advance(minutes=30)
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])
        self.assertTrue(guard.snapshot(self.clock.value)["error_tripped"])
        trigger2 = guard.on_provider_error(FakeError(429, "429 too many requests"), self.clock.value)
        self.assertEqual(trigger2.trip_count, 2)
        self.assertEqual(guard.check_blocks("main", self.clock.value)[0].code, "error_guard")
        self.clock.advance(minutes=30)
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])
        self.assertIsNone(guard.on_provider_error(FakeError(500, "server error"), self.clock.value))
        self.assertTrue(guard.on_provider_success(self.clock.value))
        self.assertFalse(guard.on_provider_success(self.clock.value))
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])

    def test_error_guard_keywords_and_mode_switch(self):
        guard = self.make_guard(modes=("error_guard",), error_codes=(400, 402, 403, 429))
        self.assertIsNotNone(guard.on_provider_error("insufficient_quota", self.clock.value))
        self.assertTrue(guard.snapshot(self.clock.value)["error_tripped"])
        guard.config.modes = ()
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])
        self.assertIsNone(guard.on_provider_error(FakeError(402, "402"), self.clock.value))
        guard.config.modes = ("error_guard",)
        guard.config.enabled = False
        self.assertIsNone(guard.on_provider_error(FakeError(402, "402"), self.clock.value))
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])

    def test_classify_error(self):
        info = classify_error(FakeError(403, "forbidden"), (400, 402, 403, 429))
        self.assertTrue(info.matched)
        self.assertEqual(info.code, 403)
        self.assertEqual(info.reason, "权限/密钥")
        info = classify_error(FakeError(None, "exceeded your current quota"), (402,))
        self.assertTrue(info.matched)
        self.assertEqual(info.reason, "额度不足/欠费")
        info = classify_error(FakeError(401, "unauthorized"), (400, 402, 403, 429))
        self.assertFalse(info.matched)
        info = classify_error(FakeError(500, "internal error"), (400, 402, 403, 429))
        self.assertFalse(info.matched)
        info = classify_error(FakeError(None, "400 tokens used"), (400, 402, 403, 429))
        self.assertFalse(info.matched)
        info = classify_error("Error code: 429 - rate limit", (400, 402, 403, 429))
        self.assertTrue(info.matched)
        self.assertEqual(info.code, 429)

    def test_disabled_counts_but_never_blocks(self):
        guard = self.make_guard(enabled=False, modes=("daily_budget",))
        guard.record_usage(5000, created_at=self.clock.value, now=self.clock.value)
        self.assertEqual(guard.check_blocks("main", self.clock.value), [])
        self.assertEqual(guard.snapshot(self.clock.value)["daily_used"], 5000)

    def test_state_persistence_and_reconcile_max(self):
        guard = self.make_guard()
        now = self.clock.value
        guard.record_usage(300, created_at=now, now=now)
        self.assertTrue(guard.save_state())
        guard2 = self.make_guard()
        self.assertEqual(guard2.snapshot(self.clock.value)["daily_used"], 300)
        guard2.reconcile(450, {"main": 450}, self.clock.value)
        self.assertEqual(guard2.snapshot(self.clock.value)["daily_used"], 450)
        guard2.reconcile(100, {"main": 100}, self.clock.value)
        self.assertEqual(guard2.snapshot(self.clock.value)["daily_used"], 450)

    def test_corrupt_state_falls_back(self):
        self.state_path.write_text("{not-json", encoding="utf-8")
        guard = self.make_guard()
        self.assertEqual(guard.snapshot(self.clock.value)["daily_used"], 0)

    def test_record_outside_period_is_ignored(self):
        guard = self.make_guard()
        old = local_dt(19, 23, 0)
        self.assertFalse(guard.record_usage(500, created_at=old, now=self.clock.value))
        self.assertEqual(guard.snapshot(self.clock.value)["daily_used"], 0)

    def test_blocked_call_is_base_exception(self):
        guard = self.make_guard()
        guard.record_usage(1000, created_at=self.clock.value, now=self.clock.value)
        with self.assertRaises(LLMBudgetBlocked) as ctx:
            guard.before_call("main", self.clock.value)
        self.assertNotIsInstance(ctx.exception, Exception)
        self.assertEqual(guard.snapshot(self.clock.value)["blocked_count"], 1)

    def test_active_time_segment_helper(self):
        segments = ((1380, 420),)
        self.assertIsNotNone(active_time_segment(local_dt(20, 23, 0), segments))
        self.assertIsNotNone(active_time_segment(local_dt(21, 6, 0), segments))
        self.assertIsNone(active_time_segment(local_dt(21, 7, 0), segments))
        self.assertIsNone(active_time_segment(local_dt(21, 12, 0), segments))


if __name__ == "__main__":
    unittest.main()
