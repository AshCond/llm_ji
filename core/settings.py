"""Configuration parsing for the LLM budget guard plugin.

The plugin keeps its user-facing configuration grouped in the AstrBot
dashboard. This module turns that nested mapping into one validated, typed
object so the runtime code never has to guess about missing or malformed
values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

PLUGIN_NAME = "astrbot_plugin_llm_budget_guard"

MODE_MANUAL_PAUSE = "manual_pause"
MODE_RESOURCE_SAVING = "resource_saving"
MODE_DAILY_BUDGET = "daily_budget"
MODE_ERROR_GUARD = "error_guard"
ALL_MODES = (
    MODE_MANUAL_PAUSE,
    MODE_RESOURCE_SAVING,
    MODE_DAILY_BUDGET,
    MODE_ERROR_GUARD,
)
MODE_LABELS = {
    MODE_MANUAL_PAUSE: "临时停用",
    MODE_RESOURCE_SAVING: "资源节省",
    MODE_DAILY_BUDGET: "每日预算",
    MODE_ERROR_GUARD: "报错熔断",
}
DEFAULT_MODES = (MODE_DAILY_BUDGET, MODE_ERROR_GUARD)

GROUP_SWITCHES = "总开关与模式"
GROUP_DAILY = "每日预算"
GROUP_SAVING = "资源节省"
GROUP_MANUAL = "临时停用"
GROUP_SOURCES = "按来源限额（可选）"
GROUP_ERRORS = "报错熔断"
GROUP_REPLY = "提示与冷却"

DEFAULT_BLOCK_REPLY = "LLM 调用已被限制：{reason}。{resume}"


@dataclass(frozen=True)
class SourceLimit:
    """A per-source daily token cap. Source is normalised to main/<plugin>."""

    source: str
    daily_tokens: int


@dataclass
class GuardConfig:
    """Validated configuration used by the guard runtime."""

    enabled: bool = True
    modes: tuple[str, ...] = DEFAULT_MODES
    daily_token_limit: int = 40_000_000
    daily_reset_time: str = "00:00"
    timezone: str = "auto"
    saving_threshold_percent: int = 80
    saving_pause_hours: int = 6
    saving_time_segments: str = ""
    parsed_time_segments: tuple[tuple[int, int], ...] = ()
    manual_pause_hours: int = 1
    source_limits: tuple[SourceLimit, ...] = ()
    error_pause_minutes: int = 30
    error_codes: tuple[int, ...] = (400, 402, 403, 429)
    error_notify: bool = True
    error_notify_max_bots: int = 3
    block_reply_enabled: bool = True
    block_reply: str = DEFAULT_BLOCK_REPLY
    block_reply_cooldown_seconds: int = 60
    timezone_obj: ZoneInfo | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def source_limit_map(self) -> dict[str, int]:
        return {item.source: item.daily_tokens for item in self.source_limits}

    @property
    def mode_labels(self) -> list[str]:
        return [MODE_LABELS.get(mode, mode) for mode in self.modes]

    @classmethod
    def from_raw(cls, raw: Any) -> "GuardConfig":
        raw_map = raw if isinstance(raw, dict) else {}
        warnings: list[str] = []
        config = cls()
        config.warnings = warnings

        config.enabled = _as_bool(
            _pick(raw_map, GROUP_SWITCHES, "enabled", True),
            True,
            warnings,
            "enabled",
        )
        config.modes = _parse_modes(
            _pick(raw_map, GROUP_SWITCHES, "modes", list(DEFAULT_MODES)),
            warnings,
        )

        config.daily_token_limit = _as_int(
            _pick(raw_map, GROUP_DAILY, "daily_token_limit", 40_000_000),
            40_000_000,
            minimum=1,
            warnings=warnings,
            name="daily_token_limit",
        )
        reset_minutes = parse_hhmm(
            _pick(raw_map, GROUP_DAILY, "daily_reset_time", "00:00")
        )
        if reset_minutes is None:
            warnings.append("daily_reset_time 不是有效的 HH:MM，已回退到 00:00")
            reset_minutes = 0
        config.daily_reset_time = f"{reset_minutes // 60:02d}:{reset_minutes % 60:02d}"

        tz_name = str(
            _pick(raw_map, GROUP_DAILY, "timezone", "auto") or "auto"
        ).strip() or "auto"
        if tz_name.lower() == "auto":
            config.timezone = "auto"
            config.timezone_obj = None
        else:
            try:
                config.timezone_obj = ZoneInfo(tz_name)
                config.timezone = tz_name
            except (ZoneInfoNotFoundError, ValueError, KeyError):
                warnings.append(f"timezone {tz_name!r} 无效，已回退到 auto")
                config.timezone = "auto"
                config.timezone_obj = None

        config.saving_threshold_percent = _as_int(
            _pick(raw_map, GROUP_SAVING, "saving_threshold_percent", 80),
            80,
            minimum=1,
            maximum=100,
            warnings=warnings,
            name="saving_threshold_percent",
        )
        config.saving_pause_hours = _as_int(
            _pick(raw_map, GROUP_SAVING, "saving_pause_hours", 6),
            6,
            minimum=1,
            maximum=168,
            warnings=warnings,
            name="saving_pause_hours",
        )
        segments_raw = str(
            _pick(raw_map, GROUP_SAVING, "saving_time_segments", "") or ""
        ).strip()
        config.saving_time_segments = segments_raw
        config.parsed_time_segments = parse_time_segments(segments_raw, warnings)

        config.manual_pause_hours = _as_int(
            _pick(raw_map, GROUP_MANUAL, "manual_pause_hours", 1),
            1,
            minimum=1,
            maximum=168,
            warnings=warnings,
            name="manual_pause_hours",
        )

        config.source_limits = _parse_source_limits(
            _pick(raw_map, GROUP_SOURCES, "source_limits", []),
            warnings,
        )

        config.error_pause_minutes = _as_int(
            _pick(raw_map, GROUP_ERRORS, "error_pause_minutes", 30),
            30,
            minimum=1,
            maximum=10080,
            warnings=warnings,
            name="error_pause_minutes",
        )
        config.error_codes = _parse_error_codes(
            _pick(raw_map, GROUP_ERRORS, "error_codes", [400, 402, 403, 429]),
            warnings,
        )
        config.error_notify = _as_bool(
            _pick(raw_map, GROUP_ERRORS, "error_notify", True),
            True,
            warnings,
            "error_notify",
        )
        config.error_notify_max_bots = _as_int(
            _pick(raw_map, GROUP_ERRORS, "error_notify_max_bots", 3),
            3,
            minimum=0,
            maximum=10,
            warnings=warnings,
            name="error_notify_max_bots",
        )

        config.block_reply_enabled = _as_bool(
            _pick(raw_map, GROUP_REPLY, "block_reply_enabled", True),
            True,
            warnings,
            "block_reply_enabled",
        )
        reply = _pick(raw_map, GROUP_REPLY, "block_reply", DEFAULT_BLOCK_REPLY)
        config.block_reply = str(reply) if reply is not None else ""
        config.block_reply_cooldown_seconds = _as_int(
            _pick(raw_map, GROUP_REPLY, "block_reply_cooldown_seconds", 60),
            60,
            minimum=0,
            maximum=86400,
            warnings=warnings,
            name="block_reply_cooldown_seconds",
        )
        return config

    def describe_modes(self) -> str:
        if not self.modes:
            return "未启用"
        return "、".join(self.mode_labels)


def _pick(raw: dict, group: str, key: str, default: Any) -> Any:
    """Read a grouped value, falling back to a flat key for old configs."""

    group_value = raw.get(group)
    if isinstance(group_value, dict) and key in group_value:
        return group_value[key]
    if key in raw:
        return raw[key]
    return default


def _as_bool(value: Any, default: bool, warnings: list[str], name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on", "是", "开"}:
            return True
        if lowered in {"false", "0", "no", "off", "否", "关"}:
            return False
    warnings.append(f"{name} 的值 {value!r} 无效，已使用默认值 {default!r}")
    return default


def _as_int(
    value: Any,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    warnings: list[str],
    name: str,
) -> int:
    if isinstance(value, bool):
        warnings.append(f"{name} 的值 {value!r} 无效，已使用默认值 {default}")
        return default
    try:
        result = int(value)
    except (TypeError, ValueError):
        warnings.append(f"{name} 的值 {value!r} 无效，已使用默认值 {default}")
        return default
    if minimum is not None and result < minimum:
        warnings.append(f"{name} 小于最小值 {minimum}，已回退到默认值 {default}")
        return default
    if maximum is not None and result > maximum:
        warnings.append(f"{name} 大于最大值 {maximum}，已回退到默认值 {default}")
        return default
    return result


def _parse_modes(value: Any, warnings: list[str]) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_MODES
    if isinstance(value, str):
        raw_items = [part.strip() for part in re.split(r"[,，;；\s]+", value) if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        warnings.append(f"modes 的值 {value!r} 无效，已使用默认模式")
        return DEFAULT_MODES

    modes: list[str] = []
    for item in raw_items:
        text = str(item).strip()
        if text in ALL_MODES:
            if text not in modes:
                modes.append(text)
        elif text:
            warnings.append(f"未知模式 {text!r}，已忽略")
    return tuple(modes)


def parse_hhmm(value: Any) -> int | None:
    """Parse HH:MM into minutes after midnight."""

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minutes = int(value)
        return minutes if 0 <= minutes < 24 * 60 else None
    text = str(value).strip()
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if not match:
        return None
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour > 23 or minute > 59:
        return None
    return hour * 60 + minute


def format_hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def parse_time_segments(
    raw: str, warnings: list[str] | None = None
) -> tuple[tuple[int, int], ...]:
    """Parse comma-separated pause segments such as 23:00-07:00,12:00-13:00."""

    warnings = warnings if warnings is not None else []
    segments: list[tuple[int, int]] = []
    if not str(raw or "").strip():
        return ()
    for index, token in enumerate(re.split(r"[,，;；]+", str(raw))):
        part = token.strip()
        if not part:
            continue
        match = re.fullmatch(
            r"\s*(\d{1,2}:\d{2})\s*[-~至到]\s*(\d{1,2}:\d{2})\s*",
            part,
        )
        if not match:
            warnings.append(f"分时段第 {index + 1} 段 {part!r} 格式无效，已忽略")
            continue
        start = parse_hhmm(match.group(1))
        end = parse_hhmm(match.group(2))
        if start is None or end is None:
            warnings.append(f"分时段第 {index + 1} 段 {part!r} 时间无效，已忽略")
            continue
        if start == end:
            warnings.append(f"分时段第 {index + 1} 段 {part!r} 起止相同，已忽略")
            continue
        segments.append((start, end))
    return tuple(segments)


def _parse_source_limits(value: Any, warnings: list[str]) -> tuple[SourceLimit, ...]:
    items: list[Any]
    if isinstance(value, dict):
        items = [{"source": key, "daily_tokens": item} for key, item in value.items()]
    elif isinstance(value, list):
        items = value
    elif value in (None, ""):
        return ()
    else:
        warnings.append("source_limits 格式无效，已忽略")
        return ()

    limits: dict[str, int] = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            warnings.append(f"来源限额第 {index + 1} 项不是对象，已忽略")
            continue
        raw_source = item.get("source")
        if raw_source is None or not str(raw_source).strip():
            warnings.append(f"来源限额第 {index + 1} 项缺少来源，已忽略")
            continue
        source = normalize_source_key(raw_source)
        tokens = _as_int(
            item.get("daily_tokens", item.get("limit", 0)),
            0,
            minimum=1,
            warnings=warnings,
            name=f"source_limits[{index}].daily_tokens",
        )
        if tokens <= 0:
            continue
        if source in limits:
            warnings.append(f"来源限额 {raw_source!r} 重复，后一项覆盖前一项")
        limits[source] = tokens
    return tuple(SourceLimit(source, tokens) for source, tokens in limits.items())


def _parse_error_codes(value: Any, warnings: list[str]) -> tuple[int, ...]:
    if value is None:
        return (400, 402, 403, 429)
    if isinstance(value, str):
        raw_items = [part.strip() for part in re.split(r"[,，;；\s]+", value) if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        warnings.append(f"error_codes 的值 {value!r} 无效，已使用默认值")
        return (400, 402, 403, 429)

    codes: list[int] = []
    for item in raw_items:
        if isinstance(item, bool):
            warnings.append(f"错误码 {item!r} 无效，已忽略")
            continue
        try:
            code = int(item)
        except (TypeError, ValueError):
            warnings.append(f"错误码 {item!r} 无效，已忽略")
            continue
        if 100 <= code <= 599:
            if code not in codes:
                codes.append(code)
        else:
            warnings.append(f"错误码 {item!r} 超出范围，已忽略")
    return tuple(codes)


def normalize_source_key(value: Any) -> str:
    """Normalise a plugin id / config alias to the stable source key."""

    if value is None:
        return "main"
    text = str(value).strip()
    if not text:
        return "main"
    lowered = text.lower()
    if lowered in {
        "main",
        "主程序",
        "主agent",
        "主 agent",
        "none",
        "null",
        "(none)",
    }:
        return "main"
    name = text.split("/")[-1].strip().lower()
    return name or "main"
