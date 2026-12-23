"""Stateful budget/diff guard for all AstrBot chat-provider calls.

This module is deliberately free of AstrBot imports so its timing, mode and
accounting rules can be unit tested without booting the host.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

from .settings import (
    MODE_DAILY_BUDGET,
    MODE_ERROR_GUARD,
    MODE_MANUAL_PAUSE,
    MODE_RESOURCE_SAVING,
    GuardConfig,
    normalize_source_key,
)

_PLUGIN_LOGGER_NAME = "astrbot.plugin.llm_ji"
_logger = logging.getLogger(_PLUGIN_LOGGER_NAME)


class LLMBudgetBlocked(BaseException):
    """Raised when the guard blocks a model call.

    It deliberately inherits BaseException rather than Exception: third-party
    plugins commonly catch Exception and send a fallback message. A blocked
    model call must abort that task before any fallback can be sent.
    """

    def __init__(self, block: "BlockReason", message: str) -> None:
        super().__init__(message)
        self.block = block
        self.message = message


@dataclass(frozen=True)
class BlockReason:
    code: str
    reason: str
    resume_at: datetime | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "reason": self.reason,
            "resume_at": self.resume_at.isoformat() if self.resume_at else None,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class Period:
    start_local: datetime
    next_reset_local: datetime
    start_utc: datetime
    next_reset_utc: datetime

    @property
    def start_utc_naive(self) -> datetime:
        return self.start_utc.replace(tzinfo=None)

    @property
    def key(self) -> str:
        return _iso(self.start_utc)


@dataclass(frozen=True)
class ErrorTrigger:
    code: int | None
    reason: str
    pause_until: datetime
    trip_count: int
    matched_text: str
    message: str = ""


@dataclass(frozen=True)
class ErrorInfo:
    code: int | None
    reason: str
    matched: bool
    keyword: str = ""
    message: str = ""


_ERROR_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("insufficient_quota", "额度不足/欠费"),
    ("quota exceeded", "额度不足/欠费"),
    ("exceeded your current quota", "额度不足/欠费"),
    ("insufficient quota", "额度不足/欠费"),
    ("billing", "额度不足/欠费"),
    ("credit", "额度不足/欠费"),
    ("余额", "额度不足/欠费"),
    ("欠费", "额度不足/欠费"),
    ("额度", "额度不足/欠费"),
    ("rate limit", "限流/额度"),
    ("too many requests", "限流/额度"),
    ("无效的令牌", "权限/密钥"),
    ("invalid_api_key", "权限/密钥"),
    ("invalid api key", "权限/密钥"),
    ("permission denied", "权限/密钥"),
    ("unauthorized", "权限/密钥"),
    ("forbidden", "权限/密钥"),
)


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _coerce_utc(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    parsed = _parse_dt(value)
    return parsed


def active_time_segment(
    now_local: datetime, segments: tuple[tuple[int, int], ...]
) -> datetime | None:
    """Return the latest end time of an active pause segment, if any."""

    if not segments:
        return None
    now_minute = now_local.hour * 60 + now_local.minute
    ends: list[datetime] = []
    for start, end in segments:
        if start == end:
            continue
        if start < end:
            active = start <= now_minute < end
            end_dt = now_local.replace(
                hour=end // 60, minute=end % 60, second=0, microsecond=0
            )
        else:
            active = now_minute >= start or now_minute < end
            end_dt = now_local.replace(
                hour=end // 60, minute=end % 60, second=0, microsecond=0
            )
            if now_minute >= start:
                end_dt = end_dt + timedelta(days=1)
        if active:
            if end_dt <= now_local:
                end_dt = end_dt + timedelta(days=1)
            ends.append(end_dt)
    return max(ends) if ends else None


def _extract_status_codes(exc: BaseException, text: str) -> list[int]:
    codes: list[int] = []

    def add(value: Any) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, int) and 100 <= value <= 599:
            if value not in codes:
                codes.append(value)
        elif isinstance(value, str) and value.strip().isdigit():
            parsed = int(value.strip())
            if 100 <= parsed <= 599 and parsed not in codes:
                codes.append(parsed)

    for obj in (
        exc,
        getattr(exc, "response", None),
        getattr(exc, "http_response", None),
        getattr(exc, "body", None),
    ):
        if obj is None:
            continue
        for attr in ("status_code", "http_status", "status", "code"):
            try:
                add(getattr(obj, attr, None))
            except Exception:
                pass
        if isinstance(obj, dict):
            for attr in ("status_code", "http_status", "status", "code"):
                add(obj.get(attr))

    # Some provider SDKs only mention the HTTP status in the rendered text.
    # Require an explicit status/error/code label so a token count such as
    # "400 tokens" is not mistaken for HTTP 400.
    for match in re.finditer(
        r"(?:status[_ ]?code|http[_ ]?status|status|error[_ ]?code|error|code)\s*[:=]?\s*([45]\d\d)\b",
        text,
        re.IGNORECASE,
    ):
        add(int(match.group(1)))
    for match in re.finditer(r"\bHTTP/\d(?:\.\d)?\s+([45]\d\d)\b", text):
        add(int(match.group(1)))
    return codes


def classify_error(
    exc: BaseException | str, configured_codes: tuple[int, ...]
) -> ErrorInfo:
    """Classify provider errors against the user's configured status codes."""

    text = exc if isinstance(exc, str) else str(exc)
    lowered = text.lower()
    keyword = ""
    reason = ""
    for needle, label in _ERROR_KEYWORDS:
        if needle in lowered:
            keyword = needle
            reason = label
            break

    codes: list[int] = []
    if not isinstance(exc, str):
        codes = _extract_status_codes(exc, text)
    else:
        for match in re.finditer(
            r"(?:status[_ ]?code|http[_ ]?status|status|error[_ ]?code|error|code)\s*[:=]?\s*([45]\d\d)\b",
            text,
            re.IGNORECASE,
        ):
            code = int(match.group(1))
            if code not in codes:
                codes.append(code)
        for match in re.finditer(r"\bHTTP/\d(?:\.\d)?\s+([45]\d\d)\b", text):
            code = int(match.group(1))
            if code not in codes:
                codes.append(code)

    code = next((item for item in codes if item in configured_codes), None)
    if code is None and codes:
        code = codes[0]

    matched = bool(code is not None and code in configured_codes)
    # Only fall back to a quota keyword when no HTTP status code was found.
    # A configured status-code list must not be bypassed by an unexpected 401/500.
    if not matched and code is None and keyword and configured_codes:
        matched = True

    if not reason:
        if code == 402:
            reason = "额度不足/欠费"
        elif code == 429:
            reason = "限流/额度"
        elif code == 403:
            reason = "权限/密钥"
        elif code == 400:
            reason = "请求/账户报错"
        else:
            reason = "模型调用报错"
    return ErrorInfo(code=code, reason=reason, matched=matched, keyword=keyword, message=text)


class BudgetGuard:
    """Holds mode state, counters and blocking decisions."""

    def __init__(
        self,
        config: GuardConfig,
        state_path: str | os.PathLike[str],
        logger: logging.Logger | None = None,
        now_fn: Any = None,
    ) -> None:
        self.config = config
        self.state_path = Path(state_path)
        self.logger = logger or _logger
        self._now_fn = now_fn
        self._lock = threading.RLock()
        self.state: dict[str, Any] = self._default_state()
        self.dirty = False
        self._load_state()

    # ------------------------------------------------------------------ state
    @staticmethod
    def _default_state() -> dict[str, Any]:
        return {
            "version": 1,
            "period_start_utc": None,
            "daily_used": 0,
            "source_usage": {},
            "threshold_triggered_period": None,
            "saving_pause_until": None,
            "manual_pause_until": None,
            "manual_pause_seen_mode": False,
            "manual_pause_seen_hours": 0,
            "error_pause_until": None,
            "error_tripped": False,
            "error_last_code": None,
            "error_last_message": "",
            "error_trip_count": 0,
            "error_providers": {},
            "blocked_count": 0,
            "last_block_code": None,
            "last_block_reason": "",
            "last_block_at": None,
            "last_notify": {},
        }

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("state is not an object")
            merged = self._default_state()
            merged.update(raw)
            if not isinstance(merged.get("source_usage"), dict):
                merged["source_usage"] = {}
            if not isinstance(merged.get("last_notify"), dict):
                merged["last_notify"] = {}
            self.state = merged
        except Exception as exc:
            self.logger.warning("状态文件读取失败，将用数据库重建：%s", exc)
            self.state = self._default_state()

    def save_state(self) -> bool:
        with self._lock:
            try:
                self.state_path.parent.mkdir(parents=True, exist_ok=True)
                payload = json.dumps(self.state, ensure_ascii=False, indent=2)
                tmp_path = self.state_path.with_name(self.state_path.name + ".tmp")
                tmp_path.write_text(payload, encoding="utf-8")
                os.replace(tmp_path, self.state_path)
                self.dirty = False
                return True
            except Exception as exc:
                self.logger.warning("状态文件写入失败：%s", exc)
                return False

    def _mark_dirty(self) -> None:
        self.dirty = True

    # ------------------------------------------------------------------ time
    def _local_tz(self):
        return self.config.timezone_obj

    def _localize(self, value: datetime) -> datetime:
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        tz = self._local_tz()
        return value.astimezone(tz) if tz is not None else value.astimezone()

    def now(self) -> datetime:
        if self._now_fn is not None:
            value = self._now_fn()
        else:
            tz = self._local_tz()
            value = datetime.now(tz) if tz is not None else datetime.now().astimezone()
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return self._localize(value)

    def period_for(self, now: datetime | None = None) -> Period:
        now_local = self._localize(now or self.now())
        hour, minute = (int(part) for part in self.config.daily_reset_time.split(":", 1))
        tzinfo = now_local.tzinfo
        today = now_local.date()
        start_date = today
        start_local = datetime.combine(start_date, dt_time(hour, minute), tzinfo=tzinfo)
        if now_local < start_local:
            start_date = today - timedelta(days=1)
            start_local = datetime.combine(start_date, dt_time(hour, minute), tzinfo=tzinfo)
        next_local = datetime.combine(
            start_date + timedelta(days=1), dt_time(hour, minute), tzinfo=tzinfo
        )
        start_utc = start_local.astimezone(timezone.utc)
        next_utc = next_local.astimezone(timezone.utc)
        return Period(start_local, next_local, start_utc, next_utc)

    def ensure_period(self, now: datetime | None = None) -> Period:
        moment = self._localize(now or self.now())
        period = self.period_for(moment)
        with self._lock:
            if self.state.get("period_start_utc") != period.key:
                self.state["period_start_utc"] = period.key
                self.state["daily_used"] = 0
                self.state["source_usage"] = {}
                self.state["threshold_triggered_period"] = None
                self.state["blocked_count"] = 0
                self.state["last_block_code"] = None
                self.state["last_block_reason"] = ""
                self.state["last_block_at"] = None
                self._mark_dirty()
        return period

    def ensure_mode_state(self, now: datetime | None = None) -> None:
        moment = self._localize(now or self.now())
        with self._lock:
            self.ensure_period(moment)
            # manual temporary pause: arm once when the mode/hours change
            manual_on = MODE_MANUAL_PAUSE in self.config.modes
            seen_mode = bool(self.state.get("manual_pause_seen_mode"))
            seen_hours = int(self.state.get("manual_pause_seen_hours") or 0)
            manual_until = _parse_dt(self.state.get("manual_pause_until"))
            if not manual_on:
                if seen_mode or manual_until is not None or seen_hours:
                    self.state["manual_pause_seen_mode"] = False
                    self.state["manual_pause_seen_hours"] = 0
                    self.state["manual_pause_until"] = None
                    self._mark_dirty()
            else:
                hours = self.config.manual_pause_hours
                if not seen_mode or seen_hours != hours:
                    manual_until = moment + timedelta(hours=hours)
                    self.state["manual_pause_seen_mode"] = True
                    self.state["manual_pause_seen_hours"] = hours
                    self.state["manual_pause_until"] = _iso(manual_until)
                    self._mark_dirty()
                    self.logger.warning(
                        "已进入临时停用：%s 小时内暂停模型调用", hours
                    )
                elif manual_until is not None and manual_until <= moment:
                    self.state["manual_pause_until"] = None
                    self._mark_dirty()

            # error circuit breaker: keep tripped flag for half-open probe
            error_on = MODE_ERROR_GUARD in self.config.modes
            error_until = _parse_dt(self.state.get("error_pause_until"))
            if not error_on:
                if (
                    self.state.get("error_tripped")
                    or error_until is not None
                    or self.state.get("error_last_code") is not None
                ):
                    self.state["error_pause_until"] = None
                    self.state["error_tripped"] = False
                    self.state["error_last_code"] = None
                    self.state["error_last_message"] = ""
                    self.state["error_providers"] = {}
                    self._mark_dirty()
            elif error_until is not None and error_until <= moment:
                self.state["error_pause_until"] = None
                self._mark_dirty()

            # resource-saving threshold pause / segments
            saving_on = MODE_RESOURCE_SAVING in self.config.modes
            saving_until = _parse_dt(self.state.get("saving_pause_until"))
            if not saving_on:
                if (
                    saving_until is not None
                    or self.state.get("threshold_triggered_period")
                ):
                    self.state["saving_pause_until"] = None
                    self.state["threshold_triggered_period"] = None
                    self._mark_dirty()
            elif saving_until is not None and saving_until <= moment:
                self.state["saving_pause_until"] = None
                self._mark_dirty()

    # ------------------------------------------------------------ accounting
    def _maybe_trigger_threshold(self, now: datetime | None = None) -> datetime | None:
        if MODE_RESOURCE_SAVING not in self.config.modes:
            return None
        if self.config.daily_token_limit <= 0:
            return None
        threshold = max(
            1,
            (self.config.daily_token_limit * self.config.saving_threshold_percent)
            // 100,
        )
        if int(self.state.get("daily_used") or 0) < threshold:
            return None
        period_key = self.state.get("period_start_utc")
        if self.state.get("threshold_triggered_period") == period_key:
            return None
        moment = self._localize(now or self.now())
        until = moment + timedelta(hours=self.config.saving_pause_hours)
        self.state["threshold_triggered_period"] = period_key
        self.state["saving_pause_until"] = _iso(until)
        self._mark_dirty()
        self.logger.warning(
            "资源节省：今日用量达到 %s%% 阈值，暂停 %s 小时",
            self.config.saving_threshold_percent,
            self.config.saving_pause_hours,
        )
        return until

    def record_usage(
        self,
        tokens: int,
        source_key: Any = "main",
        created_at: Any = None,
        now: datetime | None = None,
    ) -> bool:
        try:
            amount = int(tokens or 0)
        except (TypeError, ValueError):
            return False
        if amount <= 0:
            return False
        with self._lock:
            moment = self._localize(now or self.now())
            period = self.ensure_period(moment)
            created = _coerce_utc(created_at) if created_at is not None else moment
            if created is None:
                created = moment
            created = created.astimezone(timezone.utc)
            if created < period.start_utc or created >= period.next_reset_utc:
                return False
            key = normalize_source_key(source_key)
            self.state["daily_used"] = int(self.state.get("daily_used") or 0) + amount
            usage = self.state.setdefault("source_usage", {})
            usage[key] = int(usage.get(key) or 0) + amount
            self._mark_dirty()
            self._maybe_trigger_threshold(moment)
            return True

    def reconcile(
        self,
        total_tokens: int,
        sources: dict[str, int] | None = None,
        now: datetime | None = None,
    ) -> None:
        with self._lock:
            moment = self._localize(now or self.now())
            self.ensure_period(moment)
            try:
                total = int(total_tokens or 0)
            except (TypeError, ValueError):
                total = 0
            if total > int(self.state.get("daily_used") or 0):
                self.state["daily_used"] = total
                self._mark_dirty()
            usage = self.state.setdefault("source_usage", {})
            for raw_key, raw_value in (sources or {}).items():
                try:
                    value = int(raw_value or 0)
                except (TypeError, ValueError):
                    continue
                key = normalize_source_key(raw_key)
                if value > int(usage.get(key) or 0):
                    usage[key] = value
                    self._mark_dirty()
            self._maybe_trigger_threshold(moment)

    # --------------------------------------------------------------- blocking
    def _active_blocks_locked(
        self,
        moment: datetime,
        source_key: Any,
        include_source_limit: bool = True,
        provider_key: str | None = None,
        include_error_guard: bool = True,
    ) -> list[BlockReason]:
        blocks: list[BlockReason] = []
        period = self.period_for(moment)
        if not self.config.enabled:
            return blocks
        # Default: only the main conversation/agent is gated. Other plugins'
        # LLM calls are allowed unless the user explicitly opts in; blocking
        # them breaks proactive plugins and makes them fall back to templates.
        if (
            source_key not in ("main", "__status__")
            and not self.config.block_plugin_calls
        ):
            return blocks

        if MODE_MANUAL_PAUSE in self.config.modes:
            until = _parse_dt(self.state.get("manual_pause_until"))
            if until is not None and moment < until:
                blocks.append(BlockReason("manual_pause", "临时停用（手动）", until))

        if include_error_guard and MODE_ERROR_GUARD in self.config.modes:
            if provider_key:
                entry = (self.state.get("error_providers") or {}).get(
                    str(provider_key)
                )
                if isinstance(entry, dict):
                    until = _parse_dt(entry.get("until"))
                    if entry.get("tripped") and until is not None and moment < until:
                        code = entry.get("code")
                        label = (
                            f"模型报错熔断（{code}）"
                            if code is not None
                            else "模型报错熔断"
                        )
                        blocks.append(
                            BlockReason(
                                "error_guard",
                                label,
                                until,
                                str(entry.get("message") or "")[:200],
                            )
                        )
            else:
                until = _parse_dt(self.state.get("error_pause_until"))
                if (
                    self.state.get("error_tripped")
                    and until is not None
                    and moment < until
                ):
                    code = self.state.get("error_last_code")
                    label = (
                        f"模型报错熔断（{code}）"
                        if code is not None
                        else "模型报错熔断"
                    )
                    blocks.append(
                        BlockReason(
                            "error_guard",
                            label,
                            until,
                            str(self.state.get("error_last_message") or "")[:200],
                        )
                    )

        if MODE_DAILY_BUDGET in self.config.modes:
            if int(self.state.get("daily_used") or 0) >= self.config.daily_token_limit:
                blocks.append(
                    BlockReason(
                        "daily_budget",
                        "每日预算已用完",
                        period.next_reset_local,
                    )
                )
            elif include_source_limit:
                key = normalize_source_key(source_key)
                limit = self.config.source_limit_map.get(key)
                if limit and int(self.state.get("source_usage", {}).get(key, 0)) >= limit:
                    blocks.append(
                        BlockReason(
                            "source_limit",
                            f"来源限额已用完（{key}）",
                            period.next_reset_local,
                        )
                    )

        if MODE_RESOURCE_SAVING in self.config.modes:
            end = active_time_segment(
                self._localize(moment), self.config.parsed_time_segments
            )
            if end is not None:
                blocks.append(
                    BlockReason("saving_segment", "资源节省：分时段停用", end)
                )
            until = _parse_dt(self.state.get("saving_pause_until"))
            if until is not None and moment < until:
                blocks.append(
                    BlockReason(
                        "saving_threshold",
                        f"资源节省：达到 {self.config.saving_threshold_percent}% 阈值后停用",
                        until,
                    )
                )
        return blocks

    def blocks_source(self, source_key: Any) -> bool:
        """Whether calls from this source may be blocked."""
        return (
            normalize_source_key(source_key) == "main"
            or self.config.block_plugin_calls
        )

    def check_blocks(
        self,
        source_key: Any = "main",
        now: datetime | None = None,
        provider_key: str | None = None,
        include_error_guard: bool = True,
    ) -> list[BlockReason]:
        with self._lock:
            moment = self._localize(now or self.now())
            self.ensure_mode_state(moment)
            return self._active_blocks_locked(
                moment,
                source_key,
                provider_key=provider_key,
                include_error_guard=include_error_guard,
            )

    def status_blocks(self, now: datetime | None = None) -> list[BlockReason]:
        with self._lock:
            moment = self._localize(now or self.now())
            self.ensure_mode_state(moment)
            blocks = self._active_blocks_locked(
                moment, "__status__", include_source_limit=False
            )
            if (
                self.config.enabled
                and MODE_DAILY_BUDGET in self.config.modes
                and int(self.state.get("daily_used") or 0) < self.config.daily_token_limit
            ):
                period = self.period_for(moment)
                for limit in self.config.source_limits:
                    used = int(self.state.get("source_usage", {}).get(limit.source, 0))
                    if used >= limit.daily_tokens:
                        blocks.append(
                            BlockReason(
                                "source_limit",
                                f"来源限额已用完（{limit.source}）",
                                period.next_reset_local,
                            )
                        )
            return blocks

    def mark_blocked(self, block: BlockReason, now: datetime | None = None) -> None:
        with self._lock:
            moment = self._localize(now or self.now())
            self.state["blocked_count"] = int(self.state.get("blocked_count") or 0) + 1
            self.state["last_block_code"] = block.code
            self.state["last_block_reason"] = block.reason
            self.state["last_block_at"] = _iso(moment)
            self._mark_dirty()

    def before_call(
        self,
        source_key: Any = "main",
        now: datetime | None = None,
        provider_key: str | None = None,
    ) -> None:
        blocks = self.check_blocks(source_key, now, provider_key=provider_key)
        if not blocks:
            return None
        moment = self._localize(now or self.now())
        self.mark_blocked(blocks[0], moment)
        # Internal diagnostic only; never send this text to a user.
        raise LLMBudgetBlocked(
            blocks[0], f"预算控制：已拦截模型调用（{blocks[0].reason}）"
        )

    # --------------------------------------------------------------- messages
    def format_local(self, value: datetime | None) -> str:
        if value is None:
            return "手动处理"
        local = self._localize(value)
        return local.strftime("%Y-%m-%d %H:%M")

    # ---------------------------------------------------------- error breaker
    def on_provider_error(
        self,
        exc: BaseException | str,
        now: datetime | None = None,
        provider_key: str | None = None,
    ) -> ErrorTrigger | None:
        if isinstance(exc, LLMBudgetBlocked):
            return None
        if not self.config.enabled or MODE_ERROR_GUARD not in self.config.modes:
            return None
        info = classify_error(exc, self.config.error_codes)
        if not info.matched:
            return None
        moment = self._localize(now or self.now())
        key = str(provider_key or "__global__")
        with self._lock:
            self.ensure_period(moment)
            providers = self.state.get("error_providers")
            if not isinstance(providers, dict):
                providers = {}
                self.state["error_providers"] = providers
            entry = providers.get(key)
            if not isinstance(entry, dict):
                entry = {}
            existing_until = _parse_dt(entry.get("until"))
            if (
                entry.get("tripped")
                and existing_until is not None
                and moment < existing_until
            ):
                return None
            until = moment + timedelta(minutes=self.config.error_pause_minutes)
            trip_count = int(entry.get("trip_count") or 0) + 1
            providers[key] = {
                "tripped": True,
                "until": _iso(until),
                "code": info.code,
                "message": info.message[:300],
                "trip_count": trip_count,
            }
            self.state["error_providers"] = providers
            # Keep the legacy fields for status display and old state files.
            self.state["error_tripped"] = True
            self.state["error_pause_until"] = _iso(until)
            self.state["error_last_code"] = info.code
            self.state["error_last_message"] = info.message[:300]
            self.state["error_trip_count"] = (
                int(self.state.get("error_trip_count") or 0) + 1
            )
            self._mark_dirty()
            trigger = ErrorTrigger(
                code=info.code,
                reason=info.reason,
                pause_until=until,
                trip_count=trip_count,
                matched_text=info.message[:300],
            )
        self.logger.warning(
            "模型调用报错触发报错熔断：provider=%s code=%s reason=%s 暂停 %s 分钟（第 %s 次）",
            key,
            trigger.code,
            trigger.reason,
            self.config.error_pause_minutes,
            trigger.trip_count,
        )
        return trigger

    def on_provider_success(
        self, now: datetime | None = None, provider_key: str | None = None
    ) -> bool:
        with self._lock:
            providers = self.state.get("error_providers")
            if not isinstance(providers, dict):
                providers = {}
            key = str(provider_key) if provider_key else None
            cleared = False
            if key is not None:
                if key in providers:
                    providers.pop(key, None)
                    cleared = True
            else:
                if providers:
                    providers.clear()
                    cleared = True
                cleared = cleared or bool(
                    self.state.get("error_tripped")
                    or self.state.get("error_pause_until")
                    or self.state.get("error_last_code") is not None
                )
            self.state["error_providers"] = providers
            if not providers:
                self.state["error_pause_until"] = None
                self.state["error_tripped"] = False
                self.state["error_last_code"] = None
                self.state["error_last_message"] = ""
            elif cleared:
                first = next(
                    (v for v in providers.values() if isinstance(v, dict)), {}
                )
                self.state["error_tripped"] = bool(first.get("tripped"))
                self.state["error_pause_until"] = first.get("until")
                self.state["error_last_code"] = first.get("code")
                self.state["error_last_message"] = str(first.get("message") or "")
            if cleared:
                self._mark_dirty()
                self.logger.info("模型调用已恢复正常，报错熔断解除")
            return cleared

    # ---------------------------------------------------------------- status
    def snapshot(self, now: datetime | None = None) -> dict[str, Any]:
        with self._lock:
            moment = self._localize(now or self.now())
            period = self.ensure_period(moment)
            self.ensure_mode_state(moment)
            blocks = self.status_blocks(moment)
            used = int(self.state.get("daily_used") or 0)
            limit = self.config.daily_token_limit
            return {
                "now": moment,
                "period": period,
                "daily_used": used,
                "daily_limit": limit,
                "remaining": max(0, limit - used),
                "percent": (used / limit * 100.0) if limit else 0.0,
                "blocks": blocks,
                "modes": self.config.modes,
                "mode_labels": self.config.mode_labels,
                "blocked_count": int(self.state.get("blocked_count") or 0),
                "source_usage": dict(self.state.get("source_usage") or {}),
                "manual_pause_until": _parse_dt(self.state.get("manual_pause_until")),
                "manual_pause_seen_mode": bool(
                    self.state.get("manual_pause_seen_mode")
                ),
                "saving_pause_until": _parse_dt(self.state.get("saving_pause_until")),
                "error_tripped": bool(self.state.get("error_tripped")),
                "error_pause_until": _parse_dt(self.state.get("error_pause_until")),
                "error_last_code": self.state.get("error_last_code"),
                "error_trip_count": int(self.state.get("error_trip_count") or 0),
                "error_providers": dict(self.state.get("error_providers") or {}),
                "last_block_code": self.state.get("last_block_code"),
                "last_block_reason": self.state.get("last_block_reason"),
                "last_block_at": _parse_dt(self.state.get("last_block_at")),
            }
