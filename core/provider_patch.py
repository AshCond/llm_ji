"""Re-entrant monkey patches that put every chat-provider call behind the guard.

AstrBot routes every chat completion (main agent, tool loops, compression,
knowledge-base calls and plugin calls) through Provider.text_chat or
Provider.text_chat_stream. Wrapping those two methods plus the usage-writer
queue gives us both a global brake and exact accounting.

Wrappers are guarded by an active flag and tracked in a process-wide registry
on the target class. That matters because other plugins may wrap the same
methods on top of us: disabling this plugin must make our wrapper pass through
even when it is no longer the outermost class attribute.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from contextvars import ContextVar
from typing import Any, Callable

from .guard import (
    BlockReason,
    BudgetGuard,
    ErrorTrigger,
    LLMBudgetBlocked,
    classify_error,
)
from .settings import normalize_source_key

_logger = logging.getLogger("astrbot.plugin.llm_ji")
_CALL_STACK: ContextVar[tuple["CallTracker", ...]] = ContextVar(
    "llm_budget_guard_call_stack", default=()
)
_HOLDER_ATTR = "_llm_budget_guard_holders"


def _reset_call_stack(token: Any) -> None:
    """Reset the call stack, tolerating async-generator cleanup in another context."""
    try:
        _CALL_STACK.reset(token)
    except ValueError:
        # An async generator can be closed or finalized from a different Context
        # (for example by the event loop's task cleanup), where this token is
        # no longer valid. The context itself is being torn down, so skip it.
        pass


def current_plugin_source() -> str:
    """Return the normalized source key of the current plugin call."""

    try:
        from astrbot.core.utils.plugin_scope import current_plugin_id

        return normalize_source_key(current_plugin_id.get())
    except Exception:
        return "main"


def _holder_registry(owner: type) -> list[dict[str, Any]]:
    registry = owner.__dict__.get(_HOLDER_ATTR)
    if not isinstance(registry, list):
        registry = []
        setattr(owner, _HOLDER_ATTR, registry)
    return registry


def _register_holder(owner: type, holder: dict[str, Any]) -> None:
    registry = _holder_registry(owner)
    if not any(item is holder for item in registry):
        registry.append(holder)


def _deactivate_registry(owner: type) -> None:
    for holder in list(_holder_registry(owner)):
        holder["active"] = False
        holder["patcher"] = None


class CallTracker:
    """Tracks whether an upstream attempt already reported usage through enqueue."""

    __slots__ = ("source_key", "observed_any", "observed_with_usage", "observed_tokens")

    def __init__(self, source_key: str) -> None:
        self.source_key = normalize_source_key(source_key)
        self.observed_any = False
        self.observed_with_usage = False
        self.observed_tokens = 0

    def observe(self, record: Any) -> int:
        self.observed_any = True
        tokens = 0
        has_usage = False
        for attr in ("token_input_other", "token_input_cached", "token_output"):
            value = getattr(record, attr, None)
            if value is not None:
                has_usage = True
                try:
                    tokens += int(value or 0)
                except (TypeError, ValueError):
                    pass
        if has_usage:
            self.observed_with_usage = True
            self.observed_tokens += tokens
        return tokens


def _usage_total(usage: Any) -> int:
    if usage is None:
        return 0
    total = to_int(getattr(usage, "total", None))
    if total:
        return total
    return (
        to_int(getattr(usage, "input_other", None))
        + to_int(getattr(usage, "input_cached", None))
        + to_int(getattr(usage, "output", None))
    )


def to_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _response_total(response: Any) -> tuple[int, Any]:
    usage = getattr(response, "usage", None)
    return _usage_total(usage), usage


class ProviderPatcher:
    """Install and remove the global provider/usage-writer wrappers."""

    def __init__(
        self,
        guard: BudgetGuard,
        logger: logging.Logger | None = None,
    ) -> None:
        self.guard = guard
        self.logger = logger or _logger
        self._installed = False
        self._wrapped_enqueue = False
        self._enqueue_original: Any = None
        self._holders: list[dict[str, Any]] = []
        self._extra_holders: list[dict[str, Any]] = []

    # ------------------------------------------------------------ lifecycle
    def install(self) -> int:
        self._deactivate_all()
        self._patch_usage_writer()
        self._patch_provider_loader()
        count = self.scan()
        self._installed = True
        return count

    def _deactivate_all(self) -> None:
        """Invalidate every older wrapper generation before installing anew."""

        for owner_name in ("provider", "manager", "writer"):
            owner = None
            try:
                if owner_name == "provider":
                    from astrbot.core.provider.provider import Provider

                    owner = Provider
                elif owner_name == "manager":
                    from astrbot.core.provider.manager import ProviderManager

                    owner = ProviderManager
                else:
                    from astrbot.core.db.chat_usage_writer import ChatUsageWriter

                    owner = ChatUsageWriter
            except Exception:
                owner = None
            if owner is not None:
                _deactivate_registry(owner)

    def uninstall(self) -> None:
        self._unpatch_usage_writer()
        self._unpatch_provider_loader()
        for holder in list(self._holders):
            if holder.get("patcher") is not self:
                continue
            holder["active"] = False
            cls = holder.get("cls")
            name = holder.get("name")
            wrapper = holder.get("wrapper")
            original = holder.get("original")
            if (
                cls is not None
                and name
                and wrapper is not None
                and original is not None
                and getattr(cls, name, None) is wrapper
            ):
                try:
                    setattr(cls, name, original)
                except Exception:
                    pass
            holder["patcher"] = None
        self._holders.clear()
        self._installed = False

    def scan(self) -> int:
        """Patch every currently loaded chat provider class; return class count."""

        patched_classes: set[type] = set()
        for cls in self._iter_provider_classes():
            for name in ("text_chat", "text_chat_stream"):
                method = cls.__dict__.get(name)
                if method is None:
                    continue
                if self._wrap_provider_method(cls, name, method):
                    patched_classes.add(cls)
        self._installed = True
        return len(patched_classes)

    @property
    def installed(self) -> bool:
        return self._installed

    def covered_instances(self, provider_manager: Any) -> int:
        """Count chat-provider instances whose class is guarded by this patcher."""

        count = 0
        for inst in list(getattr(provider_manager, "provider_insts", []) or []):
            cls = type(inst)
            for name in ("text_chat", "text_chat_stream"):
                method = getattr(cls, name, None)
                holder = getattr(method, "_llm_budget_guard_holder", None)
                if (
                    isinstance(holder, dict)
                    and holder.get("active")
                    and holder.get("patcher") is self
                ):
                    count += 1
                    break
        return count

    def _remember(self, holder: dict[str, Any]) -> None:
        if not any(item is holder for item in self._holders):
            self._holders.append(holder)

    def _iter_provider_classes(self) -> list[type]:
        try:
            from astrbot.core.provider.provider import Provider
            from astrbot.core.provider.register import provider_cls_map
        except Exception:
            return []
        classes: set[type] = {Provider}
        try:
            for meta in provider_cls_map.values():
                cls = getattr(meta, "cls_type", None)
                if isinstance(cls, type) and issubclass(cls, Provider):
                    classes.add(cls)
        except Exception:
            pass
        try:
            def walk(base: type) -> None:
                for sub in base.__subclasses__():
                    if isinstance(sub, type) and issubclass(sub, Provider):
                        classes.add(sub)
                        walk(sub)

            walk(Provider)
        except Exception:
            pass
        return list(classes)

    # --------------------------------------------------------- provider patch
    def _wrap_provider_method(self, cls: type, name: str, method: Any) -> bool:
        try:
            from astrbot.core.provider.provider import Provider
        except Exception:
            Provider = None
        holder = getattr(method, "_llm_budget_guard_holder", None)
        if isinstance(holder, dict):
            # Hot reload: keep the existing wrapper and point it at this guard.
            holder["patcher"] = self
            holder["active"] = True
            holder.setdefault("cls", cls)
            holder.setdefault("name", name)
            self._remember(holder)
            if Provider is not None:
                _register_holder(Provider, holder)
            return True
        if not callable(method):
            return False
        original = method
        new_holder: dict[str, Any] = {
            "patcher": self,
            "active": True,
            "cls": cls,
            "name": name,
            "original": original,
        }
        if name == "text_chat":
            @functools.wraps(original)
            async def wrapper(provider_self, *args, **kwargs):
                patcher = new_holder.get("patcher")
                if not new_holder.get("active") or patcher is None:
                    return await original(provider_self, *args, **kwargs)
                return await patcher._invoke_chat(
                    original, provider_self, args, kwargs
                )
        else:
            @functools.wraps(original)
            async def wrapper(provider_self, *args, **kwargs):
                patcher = new_holder.get("patcher")
                if not new_holder.get("active") or patcher is None:
                    async for item in original(provider_self, *args, **kwargs):
                        yield item
                    return
                async for item in patcher._invoke_stream(
                    original, provider_self, args, kwargs
                ):
                    yield item
        new_holder["wrapper"] = wrapper
        wrapper._llm_budget_guard_holder = new_holder
        wrapper._llm_budget_guard_original = original
        wrapper._llm_budget_guard_guard = self
        try:
            setattr(cls, name, wrapper)
            self._remember(new_holder)
            if Provider is not None:
                _register_holder(Provider, new_holder)
            return True
        except Exception:
            self.logger.exception("无法包装 Provider.%s（%s）", name, cls)
            return False

    # -------------------------------------------------------------- chat call
    def _source_key(self, provider: Any) -> str:
        return current_plugin_source()

    @staticmethod
    def _provider_key(provider: Any) -> str:
        """Stable provider identity for per-provider error breakers."""
        try:
            meta = getattr(provider, "meta", None)
            if callable(meta):
                meta = meta()
            pid = getattr(meta, "id", None)
            if not pid:
                cfg = getattr(provider, "provider_config", None)
                if isinstance(cfg, dict):
                    pid = cfg.get("id")
            if not pid:
                pid = getattr(provider, "provider_id", None) or getattr(
                    provider, "id", None
                )
            if not pid:
                pid = type(provider).__name__
            return str(pid)
        except Exception:
            return type(provider).__name__

    def _guard_before(self, provider: Any) -> str:
        source_key = self._source_key(provider)
        try:
            self.guard.before_call(
                source_key, provider_key=self._provider_key(provider)
            )
        except LLMBudgetBlocked:
            raise
        except Exception:
            self.logger.exception("预算检查异常，放行本次模型调用")
        return source_key

    def _raise_if_blocked(self, provider: Any) -> None:
        blocks = self.guard.check_blocks(
            self._source_key(provider), provider_key=self._provider_key(provider)
        )
        if blocks:
            raise LLMBudgetBlocked(
                blocks[0], f"预算控制：已拦截模型调用（{blocks[0].reason}）"
            )

    def _record_fallback(self, response: Any, tracker: CallTracker, usage: Any = None) -> None:
        if tracker.observed_with_usage:
            return
        total = _usage_total(usage) if usage is not None else 0
        if total <= 0:
            total, _ = _response_total(response)
        if total <= 0:
            return
        self.guard.record_usage(
            total,
            source_key=tracker.source_key,
            created_at=self.guard.now(),
            now=self.guard.now(),
        )

    def _handle_error(self, exc: BaseException, provider: Any) -> ErrorTrigger | None:
        try:
            return self.guard.on_provider_error(
                exc, provider_key=self._provider_key(provider)
            )
        except Exception:
            self.logger.exception("报错熔断处理异常")
            return None

    def _handle_error_text(self, text: str, provider: Any) -> ErrorTrigger | None:
        try:
            if not text or not self.guard.config.error_codes:
                return None
            info = classify_error(text, self.guard.config.error_codes)
            if not info.matched:
                return None
            return self.guard.on_provider_error(
                text, provider_key=self._provider_key(provider)
            )
        except Exception:
            self.logger.exception("报错熔断文本处理异常")
            return None

    @staticmethod
    def _blocked_from_trigger(trigger: ErrorTrigger) -> LLMBudgetBlocked:
        label = (
            f"模型报错熔断（{trigger.code}）"
            if trigger.code is not None
            else "模型报错熔断"
        )
        block = BlockReason(
            "error_guard",
            label,
            trigger.pause_until,
            trigger.matched_text[:200],
        )
        return LLMBudgetBlocked(
            block, f"预算控制：模型调用报错熔断（{trigger.code}）"
        )

    def _after_response(
        self,
        response: Any,
        tracker: CallTracker,
        provider: Any,
        fallback_usage: Any = None,
    ) -> None:
        try:
            role = getattr(response, "role", None) if response is not None else None
            if role == "err":
                text = getattr(response, "completion_text", "") or str(response)
                trigger = self._handle_error_text(str(text), provider)
                if trigger is not None and self.guard.blocks_source(
                    tracker.source_key
                ):
                    raise self._blocked_from_trigger(trigger)
                return
            self._record_fallback(response, tracker, fallback_usage)
            self.guard.on_provider_success(provider_key=self._provider_key(provider))
        except LLMBudgetBlocked:
            raise
        except Exception:
            self.logger.exception("预算记账异常")

    async def _invoke_chat(
        self, original: Any, provider: Any, args: tuple, kwargs: dict
    ) -> Any:
        source_key = self._guard_before(provider)
        tracker = CallTracker(source_key)
        stack = _CALL_STACK.get()
        token = _CALL_STACK.set(stack + (tracker,))
        try:
            response = await original(provider, *args, **kwargs)
        except BaseException as exc:
            if isinstance(exc, (asyncio.CancelledError, GeneratorExit, LLMBudgetBlocked)):
                raise
            if not isinstance(exc, Exception):
                raise
            trigger = self._handle_error(exc, provider)
            if trigger is not None and self.guard.blocks_source(source_key):
                raise self._blocked_from_trigger(trigger) from exc
            self._raise_if_blocked(provider)
            raise
        finally:
            _reset_call_stack(token)
        self._after_response(response, tracker, provider)
        return response

    async def _invoke_stream(
        self, original: Any, provider: Any, args: tuple, kwargs: dict
    ):
        source_key = self._guard_before(provider)
        tracker = CallTracker(source_key)
        stack = _CALL_STACK.get()
        token = _CALL_STACK.set(stack + (tracker,))
        final_response = None
        last_usage = None
        agen = None
        try:
            agen = original(provider, *args, **kwargs)
            async for chunk in agen:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    last_usage = usage
                if not getattr(chunk, "is_chunk", False):
                    final_response = chunk
                yield chunk
        except BaseException as exc:
            if isinstance(exc, (asyncio.CancelledError, GeneratorExit, LLMBudgetBlocked)):
                raise
            if not isinstance(exc, Exception):
                raise
            trigger = self._handle_error(exc, provider)
            if trigger is not None and self.guard.blocks_source(source_key):
                raise self._blocked_from_trigger(trigger) from exc
            self._raise_if_blocked(provider)
            raise
        finally:
            if agen is not None:
                aclose = getattr(agen, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception:
                        pass
            _reset_call_stack(token)
        self._after_response(final_response, tracker, provider, last_usage)

    # ----------------------------------------------------------- usage writer
    def _patch_usage_writer(self) -> bool:
        try:
            from astrbot.core.db.chat_usage_writer import ChatUsageWriter
        except Exception:
            return False
        _deactivate_registry(ChatUsageWriter)
        original = ChatUsageWriter.__dict__.get("enqueue")
        if original is None:
            return False
        existing_holder = getattr(original, "_llm_budget_guard_holder", None)
        if isinstance(existing_holder, dict):
            existing_holder["patcher"] = self
            existing_holder["active"] = True
            existing_holder.setdefault("cls", ChatUsageWriter)
            existing_holder.setdefault("name", "enqueue")
            self._extra_holders.append(existing_holder)
            _register_holder(ChatUsageWriter, existing_holder)
            self._wrapped_enqueue = True
            self._enqueue_original = getattr(
                original, "_llm_budget_guard_original", original
            )
            return True
        if not callable(original):
            return False
        new_holder: dict[str, Any] = {
            "patcher": self,
            "active": True,
            "cls": ChatUsageWriter,
            "name": "enqueue",
            "original": original,
        }

        @functools.wraps(original)
        def enqueue(writer_self, record):
            patcher = new_holder.get("patcher")
            if not new_holder.get("active") or patcher is None:
                return original(writer_self, record)
            try:
                patcher._observe_record(record)
            except Exception:
                patcher.logger.exception("用量记录观察异常")
            return original(writer_self, record)

        new_holder["wrapper"] = enqueue
        enqueue._llm_budget_guard_holder = new_holder
        enqueue._llm_budget_guard_original = original
        enqueue._llm_budget_guard_guard = self
        try:
            ChatUsageWriter.enqueue = enqueue
        except Exception:
            self.logger.exception("无法包装 ChatUsageWriter.enqueue")
            return False
        self._wrapped_enqueue = True
        self._enqueue_original = original
        self._extra_holders.append(new_holder)
        _register_holder(ChatUsageWriter, new_holder)
        return True

    def _unpatch_usage_writer(self) -> None:
        if not self._wrapped_enqueue:
            return
        try:
            from astrbot.core.db.chat_usage_writer import ChatUsageWriter
        except Exception:
            return
        for holder in list(self._extra_holders):
            if holder.get("patcher") is not self:
                continue
            holder["active"] = False
            wrapper = holder.get("wrapper")
            original = holder.get("original")
            if (
                wrapper is not None
                and original is not None
                and ChatUsageWriter.__dict__.get("enqueue") is wrapper
            ):
                try:
                    ChatUsageWriter.enqueue = original
                except Exception:
                    pass
            holder["patcher"] = None
        self._wrapped_enqueue = False

    def _observe_record(self, record: Any) -> None:
        stack = _CALL_STACK.get()
        if stack:
            stack[-1].observe(record)
        tokens = 0
        has_usage = False
        for attr in ("token_input_other", "token_input_cached", "token_output"):
            value = getattr(record, attr, None)
            if value is not None:
                has_usage = True
                tokens += to_int(value)
        if not has_usage or tokens <= 0:
            return
        period_start = getattr(record, "created_at", None)
        plugin_id = getattr(record, "plugin_id", None)
        self.guard.record_usage(
            tokens,
            source_key=plugin_id or "main",
            created_at=period_start,
            now=self.guard.now(),
        )

    # -------------------------------------------------------- provider loader
    def _patch_provider_loader(self) -> bool:
        try:
            from astrbot.core.provider.manager import ProviderManager
        except Exception:
            return False
        _deactivate_registry(ProviderManager)
        original = ProviderManager.__dict__.get("load_provider")
        if original is None:
            return False
        existing_holder = getattr(original, "_llm_budget_guard_holder", None)
        if isinstance(existing_holder, dict):
            existing_holder["patcher"] = self
            existing_holder["active"] = True
            existing_holder.setdefault("cls", ProviderManager)
            existing_holder.setdefault("name", "load_provider")
            self._extra_holders.append(existing_holder)
            _register_holder(ProviderManager, existing_holder)
            return True
        if not callable(original):
            return False
        new_holder: dict[str, Any] = {
            "patcher": self,
            "active": True,
            "cls": ProviderManager,
            "name": "load_provider",
            "original": original,
        }

        @functools.wraps(original)
        async def load_provider(manager_self, *args, **kwargs):
            patcher = new_holder.get("patcher")
            if not new_holder.get("active") or patcher is None:
                return await original(manager_self, *args, **kwargs)
            result = await original(manager_self, *args, **kwargs)
            try:
                patcher.scan()
            except Exception:
                patcher.logger.exception("新 Provider 加载后的预算包装失败")
            return result

        new_holder["wrapper"] = load_provider
        load_provider._llm_budget_guard_holder = new_holder
        load_provider._llm_budget_guard_original = original
        load_provider._llm_budget_guard_guard = self
        try:
            ProviderManager.load_provider = load_provider
        except Exception:
            self.logger.exception("无法包装 ProviderManager.load_provider")
            return False
        self._extra_holders.append(new_holder)
        _register_holder(ProviderManager, new_holder)
        return True

    def _unpatch_provider_loader(self) -> None:
        try:
            from astrbot.core.provider.manager import ProviderManager
        except Exception:
            return
        for holder in list(self._extra_holders):
            if holder.get("patcher") is not self:
                continue
            holder["active"] = False
            wrapper = holder.get("wrapper")
            original = holder.get("original")
            if (
                wrapper is not None
                and original is not None
                and ProviderManager.__dict__.get("load_provider") is wrapper
            ):
                try:
                    ProviderManager.load_provider = original
                except Exception:
                    pass
            holder["patcher"] = None
