"""LLM 预算守卫（astrbot_plugin_llm_budget_guard）插件入口。

把 AstrBot 的聊天模型调用统一挂到预算闸门下：每日 token 上限、分时段资源节省、
手动临时停用、报错熔断，以及可选的按来源限额。只拦截模型调用，不拦指令管线。

为什么做这个插件：
AstrBot 自带的用量统计只负责记账，不会在额度快烧完时踩刹车；插件又能直接
调用 LLM，主程序很难逐一管住。本插件把用量账本变成全局闸门，所有聊天模型
调用统一计数，达到上限/阈值/静默时段/手动临时停用时只拦模型调用，指令照常
响应。所有停用都会自动恢复或有上限，默认只开每日预算与报错熔断。
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, StarTools

from .core.database import UsageSnapshot, fetch_period_usage
from .core.guard import BudgetGuard, ErrorTrigger
from .core.notifier import AdminNotifier
from .core.provider_patch import ProviderPatcher
from .core.settings import (
    MODE_DAILY_BUDGET,
    MODE_ERROR_GUARD,
    MODE_MANUAL_PAUSE,
    MODE_RESOURCE_SAVING,
    PLUGIN_NAME,
    GuardConfig,
)

VERSION = "1.0.0"


def _plugin_data_dir() -> Path:
    try:
        return Path(StarTools.get_data_dir(PLUGIN_NAME))
    except Exception:
        try:
            from astrbot.core.utils.astrbot_path import get_astrbot_data_path

            data_dir = Path(get_astrbot_data_path()) / "plugin_data" / PLUGIN_NAME
            data_dir.mkdir(parents=True, exist_ok=True)
            return data_dir
        except Exception:
            data_dir = Path.cwd() / "data" / "plugin_data" / PLUGIN_NAME
            data_dir.mkdir(parents=True, exist_ok=True)
            return data_dir


class LLMBudgetGuardPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig) -> None:
        super().__init__(context)
        self.config = config
        self.guard: BudgetGuard | None = None
        self.patcher: ProviderPatcher | None = None
        self.notifier: AdminNotifier | None = None
        self._maintenance_task: asyncio.Task | None = None
        self._notify_tasks: set[asyncio.Task] = set()
        self._provider_count = 0
        self._provider_instance_count = 0
        self._db_ok = False
        self._last_db_error = ""
        self._last_db_sync: Any = None
        self._source_names: dict[str, str] = {}

    # ------------------------------------------------------------ lifecycle
    async def initialize(self) -> None:
        cfg = GuardConfig.from_raw(self.config)
        for warning in cfg.warnings:
            self.logger.warning("配置提示：%s", warning)

        data_dir = _plugin_data_dir()
        self.guard = BudgetGuard(
            cfg,
            data_dir / "state.json",
            logger=self.logger,
        )
        self.notifier = AdminNotifier(
            self.context,
            self.logger,
            max_alternatives=cfg.error_notify_max_bots,
        )
        self.patcher = ProviderPatcher(
            self.guard,
            self.logger,
            on_error_trigger=self._on_error_trigger,
        )
        self._provider_count = self.patcher.install()
        self._provider_instance_count = self.patcher.covered_instances(
            getattr(self.context, "provider_manager", None)
        )
        self.logger.info(
            "LLM预算守卫：已挂载 %s 个 Provider 类，覆盖 %s 个聊天 Provider 实例",
            self._provider_count,
            self._provider_instance_count,
        )

        await self._reconcile_db(initial=True)
        self._maintenance_task = asyncio.create_task(
            self._maintenance_loop(), name="llm_budget_guard_maintenance"
        )
        snap = self.guard.snapshot()
        self.logger.info(
            "LLM预算守卫启动：模式=%s 今日=%s/%s tokens Provider 类=%s（聊天实例待 AstrBot 加载完成后统计）",
            "、".join(snap["mode_labels"]) or "未启用",
            f"{snap['daily_used']:,}",
            f"{snap['daily_limit']:,}",
            self._provider_count,
        )
        if self._db_ok:
            self.logger.info("LLM预算守卫：chat_request_stats 可读，已按数据库基线对账")
        else:
            self.logger.warning(
                "LLM预算守卫：chat_request_stats 暂不可读，当前用状态文件/内存计数"
            )

    async def terminate(self) -> None:
        task = self._maintenance_task
        self._maintenance_task = None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        notify_tasks = list(self._notify_tasks)
        if notify_tasks:
            # Let an in-flight alert finish briefly before reloading the plugin.
            _, pending = await asyncio.wait(notify_tasks, timeout=3)
            for notify_task in pending:
                notify_task.cancel()
        self._notify_tasks.clear()
        if self.patcher is not None:
            self.patcher.uninstall()
        if self.guard is not None:
            self.guard.save_state()
        self.logger.info("LLM预算守卫已停止，Provider 包装已还原")

    @filter.on_astrbot_loaded()
    async def _on_astrbot_loaded(self) -> None:
        if self.patcher is not None:
            self._provider_count = self.patcher.scan()
            self._provider_instance_count = self.patcher.covered_instances(
                getattr(self.context, "provider_manager", None)
            )
            self.logger.info(
                "LLM预算守卫：AstrBot 加载完成，Provider 类=%s，聊天实例=%s",
                self._provider_count,
                self._provider_instance_count,
            )

    async def _maintenance_loop(self) -> None:
        tick = 0
        while True:
            try:
                await asyncio.sleep(2)
                tick += 1
                guard = self.guard
                if guard is None:
                    continue
                if guard.dirty:
                    guard.save_state()
                if tick % 15 == 0 and self.patcher is not None:
                    count = self.patcher.scan()
                    instances = self.patcher.covered_instances(
                        getattr(self.context, "provider_manager", None)
                    )
                    if (
                        count != self._provider_count
                        or instances != self._provider_instance_count
                    ):
                        self._provider_count = count
                        self._provider_instance_count = instances
                        self.logger.info(
                            "LLM预算守卫：Provider 扫描更新为 %s 个类，覆盖 %s 个聊天实例",
                            count,
                            instances,
                        )
                if tick % 30 == 0:
                    await self._reconcile_db()
            except asyncio.CancelledError:
                raise
            except Exception:
                self.logger.exception("LLM预算守卫维护循环异常")

    async def _reconcile_db(self, initial: bool = False) -> UsageSnapshot | None:
        guard = self.guard
        if guard is None:
            return None
        now = guard.now()
        period = guard.ensure_period(now)
        try:
            snapshot = await fetch_period_usage(
                self.context.get_db(), period.start_utc_naive
            )
        except Exception as exc:
            self._db_ok = False
            message = f"{type(exc).__name__}: {exc}"
            if message != self._last_db_error:
                self.logger.warning(
                    "LLM预算守卫：读取 chat_request_stats 失败，暂用内存计数：%s",
                    message,
                )
                self._last_db_error = message
            return None
        self._db_ok = True
        self._last_db_error = ""
        self._last_db_sync = now
        guard.reconcile(snapshot.total, snapshot.sources, now)
        if initial and snapshot.total:
            self.logger.info(
                "LLM预算守卫：已从数据库载入今日用量 %s tokens（%s 条）",
                f"{snapshot.total:,}",
                snapshot.record_count,
            )
        return snapshot

    # ------------------------------------------------------------- blocking
    @filter.on_llm_request()
    async def _on_llm_request(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        try:
            guard = self.guard
            if guard is None:
                return
            now = guard.now()
            blocks = guard.check_blocks("main", now)
            if not blocks:
                return
            guard.mark_blocked(blocks[0], now)
            if not guard.config.block_reply_enabled:
                event.stop_event()
                return
            session_key = str(getattr(event, "unified_msg_origin", "") or "")
            if not guard.should_notify(
                session_key, now, guard.config.block_reply_cooldown_seconds
            ):
                event.stop_event()
                return
            text = guard.render_block_message(blocks[0], now)
            # Set the friendly result first, then stop: AstrBot's stop_event()
            # preserves an existing result chain, while a later set_result would
            # replace the stop-typed result.
            event.set_result(event.plain_result(text))
            event.stop_event()
        except Exception:
            self.logger.exception("预算拦截钩子异常，放行本次请求")

    # -------------------------------------------------------------- command
    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("查看限制")
    async def view_limits(self, event: AstrMessageEvent):
        event.stop_event()
        try:
            text = await self._build_status_text()
        except Exception as exc:
            self.logger.exception("查看限制生成状态失败")
            text = f"LLM 预算守卫状态读取失败：{type(exc).__name__}: {exc}"
        yield event.plain_result(text)

    async def _build_status_text(self) -> str:
        guard = self.guard
        if guard is None:
            return "LLM 预算守卫尚未初始化"
        # Refresh against the ledger before rendering so the command never shows
        # a stale "normal" state while the database already crossed the limit.
        db_snapshot = await self._reconcile_db()
        now = guard.now()
        snap = guard.snapshot(now)
        cfg = guard.config
        lines: list[str] = ["LLM 预算守卫"]

        modes = snap["mode_labels"]
        lines.append("模式：" + ("、".join(modes) if modes else "未启用（只统计）"))
        if not cfg.enabled:
            lines.append("拦截：已关闭（只统计，不拦截）")

        used = int(snap["daily_used"])
        limit = int(snap["daily_limit"])
        percent = float(snap["percent"])
        lines.append(f"今日：{used:,} / {limit:,} tokens（{percent:.1f}%）")
        lines.append(f"剩余：{int(snap['remaining']):,}")
        lines.append(f"重置：{guard.format_local(snap['period'].next_reset_local)}")

        blocks = snap["blocks"]
        if blocks:
            lines.append("状态：已停用")
            for block in blocks:
                lines.append(
                    f"  - {block.reason}；恢复：{guard.format_local(block.resume_at)}"
                )
        else:
            lines.append("状态：正常")
        lines.append(f"今日拦截：{int(snap['blocked_count'])} 次")

        if MODE_MANUAL_PAUSE in cfg.modes:
            until = snap.get("manual_pause_until")
            if until is not None and now < until:
                lines.append(
                    f"临时停用：停用至 {guard.format_local(until)}"
                    f"（{cfg.manual_pause_hours} 小时）"
                )
            elif snap.get("manual_pause_seen_mode"):
                lines.append("临时停用：已到期（取消再勾或改小时数可重新停用）")
            else:
                lines.append("临时停用：已启用，等待计时")
        if MODE_RESOURCE_SAVING in cfg.modes:
            segments = cfg.saving_time_segments or "未设置"
            lines.append(
                f"资源节省：阈值 {cfg.saving_threshold_percent}% / "
                f"暂停 {cfg.saving_pause_hours} 小时 / 分时段 {segments}"
            )
            saving_until = snap.get("saving_pause_until")
            if saving_until is not None:
                lines.append(
                    f"  阈值暂停至：{guard.format_local(saving_until)}"
                )
        if MODE_ERROR_GUARD in cfg.modes:
            error_until = snap.get("error_pause_until")
            if error_until is not None and now < error_until:
                code = snap.get("error_last_code")
                lines.append(
                    f"报错熔断：停用至 {guard.format_local(error_until)}"
                    f"（第 {snap.get('error_trip_count', 0)} 次，错误码 {code}）"
                )
            elif snap.get("error_tripped"):
                lines.append(
                    "报错熔断：已到期待探测（下一次调用成功即解除，仍报错会再次停用）"
                )
            else:
                lines.append("报错熔断：未触发")
        if cfg.source_limits and MODE_DAILY_BUDGET in cfg.modes:
            parts: list[str] = []
            for item in cfg.source_limits[:4]:
                source_used = int(snap["source_usage"].get(item.source, 0))
                parts.append(
                    f"{self._source_display(item.source)} "
                    f"{source_used:,}/{item.daily_tokens:,}"
                )
            suffix = "…" if len(cfg.source_limits) > 4 else ""
            lines.append("来源限额：" + "；".join(parts) + suffix)

        if db_snapshot is not None:
            top_sources = db_snapshot.top_sources[:3]
            top_models = db_snapshot.top_models[:1]
        else:
            top_sources = sorted(
                snap["source_usage"].items(), key=lambda item: item[1], reverse=True
            )[:3]
            top_models = []
        if top_sources:
            parts = [
                f"{self._source_display(key)} {int(tokens):,}"
                for key, tokens in top_sources
                if int(tokens or 0) > 0
            ]
            if parts:
                lines.append("来源 Top：" + " / ".join(parts))
        if top_models:
            model, tokens = top_models[0]
            if int(tokens or 0) > 0:
                lines.append(f"模型 Top：{model} {int(tokens):,}")

        if self.patcher is not None:
            self._provider_instance_count = self.patcher.covered_instances(
                getattr(self.context, "provider_manager", None)
            )
        db_state = "数据库+实时" if self._db_ok else "数据库不可用，当前为内存计数"
        lines.append(
            f"拦截：已挂载 {self._provider_count} 个 Provider 类，覆盖 "
            f"{self._provider_instance_count} 个聊天 Provider 实例；统计：{db_state}"
        )
        return "\n".join(lines)

    def _source_display(self, key: str) -> str:
        if key == "main":
            return "主程序"
        if key in self._source_names:
            return self._source_names[key]
        display = key
        try:
            from astrbot.core.star.star import star_registry

            for metadata in star_registry:
                name = (getattr(metadata, "name", "") or "").lower()
                plugin_id = (getattr(metadata, "plugin_id", "") or "").lower()
                if key == name or key == plugin_id or key == plugin_id.split("/")[-1]:
                    display = (
                        getattr(metadata, "display_name", None)
                        or getattr(metadata, "name", None)
                        or key
                    )
                    break
        except Exception:
            pass
        self._source_names[key] = display
        return display

    # ---------------------------------------------------------- error notify
    def _on_error_trigger(self, trigger: ErrorTrigger) -> None:
        if self.guard is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.logger.warning(
                "LLM预算守卫：报错熔断触发但当前没有运行中的事件循环，跳过通知"
            )
            return
        context_info = self._current_notify_context()
        task = loop.create_task(
            self._notify_error(trigger, context_info),
            name="llm_budget_guard_error_notify",
        )
        self._notify_tasks.add(task)
        task.add_done_callback(self._notify_tasks.discard)

    @staticmethod
    def _current_notify_context() -> dict[str, Any]:
        try:
            from astrbot.core.platform.astr_message_event import (
                current_message_event,
            )

            event = current_message_event.get()
        except Exception:
            event = None
        if event is None:
            return {"umo": None, "platform_id": None, "platform_name": None}
        try:
            umo = getattr(event, "unified_msg_origin", None)
        except Exception:
            umo = None
        try:
            platform_id = event.get_platform_id()
        except Exception:
            platform_id = None
        try:
            platform_name = event.get_platform_name()
        except Exception:
            platform_name = None
        if platform_id is None and isinstance(umo, str) and ":" in umo:
            platform_id = umo.split(":", 1)[0] or None
        return {
            "umo": umo,
            "platform_id": platform_id,
            "platform_name": platform_name,
        }

    def _render_error_notice(self, trigger: ErrorTrigger) -> str:
        guard = self.guard
        assert guard is not None
        cfg = guard.config
        snap = guard.snapshot()
        used = int(snap["daily_used"])
        limit = int(snap["daily_limit"])
        if trigger.code is not None:
            code_text = f"{trigger.code}（{trigger.reason}）"
        else:
            code_text = trigger.reason
        prefix = "仍未恢复：" if trigger.trip_count > 1 else ""
        return (
            "【LLM 预算守卫】"
            + prefix
            + f"检测到模型调用报错 {code_text}。"
            + f"已自动停用 LLM {cfg.error_pause_minutes} 分钟，"
            + f"预计 {guard.format_local(trigger.pause_until)} 恢复。"
            + "到点会放行下一次真实调用探测；仍报错会继续停用同样时长，调用成功才解除。"
            + f"今日用量：{used:,} / {limit:,}。"
            + "如已充值无需改配置；也可在配置页取消勾选「报错熔断」立即解除。"
        )

    async def _notify_error(
        self, trigger: ErrorTrigger, context_info: dict[str, Any]
    ) -> None:
        guard = self.guard
        if guard is None or self.notifier is None:
            return
        if not guard.config.error_notify:
            return
        try:
            text = self._render_error_notice(trigger)
            result = await self.notifier.notify(
                text,
                current_umo=context_info.get("umo"),
                current_platform_id=context_info.get("platform_id"),
                current_platform_name=context_info.get("platform_name"),
                max_alternatives=guard.config.error_notify_max_bots,
            )
            if result.success:
                self.logger.info("LLM预算守卫：报错熔断通知已发送")
        except Exception:
            self.logger.critical(
                "【红色告警】LLM 预算守卫报错通知异常，请检查通知链路",
                exc_info=True,
            )
