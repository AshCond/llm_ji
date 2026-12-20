"""Admin notification with multi-instance bot fallback.

The first attempt goes to the chat where the error happened. If that bot or
session cannot send, the notifier tries up to N other running platform
instances and sends a private message to AstrBot's configured admins_id. When
every attempt fails it writes a red (CRITICAL) log report.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from astrbot.api.event import MessageChain

_logger = logging.getLogger("astrbot.plugin.astrbot_plugin_llm_budget_guard")


@dataclass
class NotifyResult:
    success: bool
    attempts: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""


class AdminNotifier:
    def __init__(
        self,
        context: Any,
        logger: logging.Logger | None = None,
        max_alternatives: int = 3,
    ) -> None:
        self.context = context
        self.logger = logger or _logger
        self.max_alternatives = max(0, int(max_alternatives))

    def _admin_ids(self) -> list[str]:
        try:
            config = self.context.get_config()
            raw = config.get("admins_id", []) if hasattr(config, "get") else []
        except Exception:
            raw = []
        if isinstance(raw, str):
            raw = [part.strip() for part in raw.split(",") if part.strip()]
        admins: list[str] = []
        for item in raw or []:
            value = str(item).strip()
            if value and value not in admins:
                admins.append(value)
        return admins

    def _platforms(self) -> list[Any]:
        manager = getattr(self.context, "platform_manager", None) or getattr(
            self.context, "platform_mgr", None
        )
        if manager is None:
            return []
        insts = getattr(manager, "platform_insts", None)
        if insts is None and hasattr(manager, "get_insts"):
            try:
                insts = manager.get_insts()
            except Exception:
                insts = None
        return list(insts or [])

    @staticmethod
    def _platform_running(platform: Any) -> bool:
        status = getattr(platform, "status", None)
        if status is None:
            return True
        value = getattr(status, "value", status)
        return str(value).lower() == "running"

    @staticmethod
    def _meta(platform: Any) -> Any:
        try:
            return platform.meta()
        except Exception:
            return None

    async def notify(
        self,
        text: str,
        *,
        current_umo: str | None = None,
        current_platform_id: str | None = None,
        current_platform_name: str | None = None,
        max_alternatives: int | None = None,
    ) -> NotifyResult:
        admins = self._admin_ids()
        platforms = self._platforms()
        attempts: list[dict[str, Any]] = []
        max_alt = self.max_alternatives if max_alternatives is None else max(0, int(max_alternatives))

        async def send(target: str, bot: str, kind: str) -> bool:
            try:
                # A fresh chain per attempt: a failed adapter must not consume or
                # mutate the message for the next fallback bot.
                ok = await self.context.send_message(
                    target, MessageChain().message(text)
                )
                success = bool(ok)
                attempts.append(
                    {
                        "bot": bot,
                        "target": target,
                        "kind": kind,
                        "ok": success,
                    }
                )
                return success
            except Exception as exc:
                attempts.append(
                    {
                        "bot": bot,
                        "target": target,
                        "kind": kind,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                return False

        # 1. Prefer the conversation where the provider error happened.
        if current_umo:
            if await send(current_umo, str(current_platform_id or "?"), "current_session"):
                return NotifyResult(True, attempts)

        # 2. Same bot, but a private admin session (the current session may be a group).
        current_platform = None
        if current_platform_id:
            for platform in platforms:
                meta = self._meta(platform)
                if meta is not None and str(getattr(meta, "id", "")) == str(current_platform_id):
                    current_platform = platform
                    break
        if current_platform is not None and admins:
            meta = self._meta(current_platform)
            if meta is not None:
                if not current_platform_name:
                    current_platform_name = str(getattr(meta, "name", "") or "") or None
            if (
                meta is not None
                and getattr(meta, "support_proactive_message", True)
                and self._platform_running(current_platform)
            ):
                for admin in admins:
                    target = f"{meta.id}:FriendMessage:{admin}"
                    if await send(target, str(meta.id), "current_bot_admin"):
                        return NotifyResult(True, attempts)

        # 3. Switch to other running bots, at most max_alt instances.
        # If we do not know the current adapter type, never broadcast an admin
        # id to an arbitrary adapter; log a red report instead.
        if not current_platform_name:
            report = (
                "【红色告警】LLM 预算守卫通知失败：无法确定当前 bot 的适配器类型，"
                "为避免把管理员账号发到不匹配的平台，已停止跨 bot 切换。"
            )
            self.logger.critical(report)
            return NotifyResult(False, attempts, report)
        candidates: list[tuple[int, int, Any, Any]] = []
        for index, platform in enumerate(platforms):
            meta = self._meta(platform)
            if meta is None:
                continue
            pid = str(getattr(meta, "id", ""))
            if pid == str(current_platform_id or ""):
                continue
            # Only switch between instances of the same adapter type. An
            # admins_id from QQ must not be sent to a Telegram/WebChat bot.
            if current_platform_name and str(getattr(meta, "name", "")) != str(current_platform_name):
                continue
            if not getattr(meta, "support_proactive_message", True):
                continue
            if not self._platform_running(platform):
                continue
            priority = 0 if (
                current_platform_name
                and str(getattr(meta, "name", "")) == str(current_platform_name)
            ) else 1
            candidates.append((priority, index, platform, meta))
        candidates.sort(key=lambda item: (item[0], item[1]))
        for _, _, platform, meta in candidates[:max_alt]:
            pid = str(getattr(meta, "id", ""))
            if not admins:
                attempts.append(
                    {
                        "bot": pid,
                        "target": "",
                        "kind": "admin",
                        "ok": False,
                        "error": "no admins_id configured",
                    }
                )
                continue
            for admin in admins:
                target = f"{meta.id}:FriendMessage:{admin}"
                if await send(target, pid, "fallback_bot_admin"):
                    return NotifyResult(True, attempts)

        # 4. Every attempt failed: red report in the AstrBot log.
        summary = []
        for attempt in attempts[-8:]:
            detail = attempt.get("error") or ("ok" if attempt.get("ok") else "returned False")
            summary.append(
                f"{attempt.get('bot')}->{attempt.get('target')}[{attempt.get('kind')}]: {detail}"
            )
        if not summary:
            summary.append("没有可用的发送目标（admins_id 为空且没有当前会话）")
        report = (
            "【红色告警】LLM 预算守卫通知全部发送失败，"
            f"已将告警写入日志。尝试明细：{' | '.join(summary)}"
        )
        self.logger.critical(report)
        return NotifyResult(False, attempts, report)
