"""Minimal AstrBot stubs for unit tests (no runtime dependency)."""

from __future__ import annotations

import logging
import sys
import tempfile
import types
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace


def install() -> None:
    if "astrbot" in sys.modules and getattr(sys.modules["astrbot"], "_budget_guard_stub", False):
        return

    astrbot = types.ModuleType("astrbot")
    astrbot._budget_guard_stub = True
    api = types.ModuleType("astrbot.api")
    event_mod = types.ModuleType("astrbot.api.event")
    provider_api = types.ModuleType("astrbot.api.provider")
    star_api = types.ModuleType("astrbot.api.star")

    class AstrBotConfig(dict):
        pass

    class Star:
        def __init__(self, context, config=None):
            self.context = context
            self.config = config
            self.logger = logging.getLogger("test_llm_budget_guard")

    class StarTools:
        data_root = tempfile.gettempdir()

        @classmethod
        def get_data_dir(cls, plugin_name=None):
            path = Path(cls.data_root) / "plugin_data" / str(plugin_name)
            path.mkdir(parents=True, exist_ok=True)
            return path

    class Context:
        pass

    class AstrMessageEvent:
        def __init__(self, umo="test:GroupMessage:1", platform_id="bot1", platform_name="aiocqhttp"):
            self.stopped = False
            self.results = []
            self.unified_msg_origin = umo
            self._platform_id = platform_id
            self._platform_name = platform_name

        def stop_event(self):
            self.stopped = True

        def is_stopped(self):
            return self.stopped

        def plain_result(self, text):
            return {"text": text}

        def set_result(self, result):
            self.results.append(result)

        def get_platform_id(self):
            return self._platform_id

        def get_platform_name(self):
            return self._platform_name

    class MessageChain:
        def __init__(self):
            self.chain = []

        def message(self, text):
            self.chain.append(text)
            return self

    class PermissionTypeEnum:
        ADMIN = "admin"
        MEMBER = "member"

    PermissionType = PermissionTypeEnum

    class _Filter:
        PermissionType = PermissionTypeEnum

        def command(self, *args, **kwargs):
            return lambda fn: fn

        def permission_type(self, *args, **kwargs):
            return lambda fn: fn

        def on_llm_request(self, *args, **kwargs):
            return lambda fn: fn

        def on_astrbot_loaded(self, *args, **kwargs):
            return lambda fn: fn

        def event_message_type(self, *args, **kwargs):
            return lambda fn: fn

    class ProviderRequest:
        pass

    class LLMResponse:
        def __init__(self, role="assistant", completion_text="", usage=None, is_chunk=False):
            self.role = role
            self.completion_text = completion_text
            self.usage = usage
            self.is_chunk = is_chunk

    class Provider:
        async def text_chat(self, *args, **kwargs):
            raise NotImplementedError

        async def text_chat_stream(self, *args, **kwargs):
            if False:
                yield None
            raise NotImplementedError

    class ChatUsageWriter:
        records = []

        def enqueue(self, record):
            self.__class__.records.append(record)

    provider_cls_map = {}

    api.AstrBotConfig = AstrBotConfig
    api.logger = logging.getLogger("astrbot")
    event_mod.AstrMessageEvent = AstrMessageEvent
    event_mod.MessageChain = MessageChain
    event_mod.filter = _Filter()
    provider_api.ProviderRequest = ProviderRequest
    provider_api.LLMResponse = LLMResponse
    star_api.Context = Context
    star_api.Star = Star
    star_api.StarTools = StarTools

    core = types.ModuleType("astrbot.core")
    provider_pkg = types.ModuleType("astrbot.core.provider")
    provider_mod = types.ModuleType("astrbot.core.provider.provider")
    provider_mod.Provider = Provider
    register_mod = types.ModuleType("astrbot.core.provider.register")
    register_mod.provider_cls_map = provider_cls_map
    db_pkg = types.ModuleType("astrbot.core.db")
    writer_mod = types.ModuleType("astrbot.core.db.chat_usage_writer")
    writer_mod.ChatUsageWriter = ChatUsageWriter
    db_po_mod = types.ModuleType("astrbot.core.db.po")
    utils_pkg = types.ModuleType("astrbot.core.utils")
    plugin_scope = types.ModuleType("astrbot.core.utils.plugin_scope")
    plugin_scope.current_plugin_id = ContextVar("current_plugin_id", default=None)
    path_mod = types.ModuleType("astrbot.core.utils.astrbot_path")
    path_mod.get_astrbot_data_path = lambda: str(StarTools.data_root)
    platform_pkg = types.ModuleType("astrbot.core.platform")
    platform_event = types.ModuleType("astrbot.core.platform.astr_message_event")
    platform_event.current_message_event = ContextVar("current_message_event", default=None)
    star_pkg = types.ModuleType("astrbot.core.star")
    star_mod = types.ModuleType("astrbot.core.star.star")
    star_mod.star_registry = [
        SimpleNamespace(
            name="astrbot_plugin_test",
            display_name="测试插件",
            plugin_id="author/astrbot_plugin_test",
        )
    ]
    message_pkg = types.ModuleType("astrbot.core.message")
    message_result = types.ModuleType("astrbot.core.message.message_event_result")

    modules = {
        "astrbot": astrbot,
        "astrbot.api": api,
        "astrbot.api.event": event_mod,
        "astrbot.api.provider": provider_api,
        "astrbot.api.star": star_api,
        "astrbot.core": core,
        "astrbot.core.provider": provider_pkg,
        "astrbot.core.provider.provider": provider_mod,
        "astrbot.core.provider.register": register_mod,
        "astrbot.core.db": db_pkg,
        "astrbot.core.db.chat_usage_writer": writer_mod,
        "astrbot.core.db.po": db_po_mod,
        "astrbot.core.utils": utils_pkg,
        "astrbot.core.utils.plugin_scope": plugin_scope,
        "astrbot.core.utils.astrbot_path": path_mod,
        "astrbot.core.platform": platform_pkg,
        "astrbot.core.platform.astr_message_event": platform_event,
        "astrbot.core.star": star_pkg,
        "astrbot.core.star.star": star_mod,
        "astrbot.core.message": message_pkg,
        "astrbot.core.message.message_event_result": message_result,
    }
    for name, module in modules.items():
        sys.modules[name] = module
    api.event = event_mod
    api.star = star_api
    api.provider = provider_api
    astrbot.api = api
    astrbot.core = core
    core.provider = provider_pkg
    core.db = db_pkg
    core.utils = utils_pkg
    core.platform = platform_pkg
    core.star = star_pkg


install()
