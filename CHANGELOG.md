# Changelog

All notable changes to this project will be documented in this file.

## [1.0.1] - 2026-12-21

### 变更

- 插件 ID 改为 `llm_ji`，显示名改为「预算控制」；插件目录、数据目录、配置文件名与 GitHub 仓库同步改名。
- 新增插件 logo：根目录 `logo.png`。
- 最低 AstrBot 版本从 `>=4.30.5` 降到 `>=4.30.0`。
- 状态目录改为 `data/plugin_data/llm_ji/state.json`，配置文件名改为 `llm_ji_config.json`。

### 升级说明

- 从旧 ID `astrbot_plugin_llm_budget_guard` 升级时先卸载旧版，不要勾选删除数据；本机已迁移旧配置与状态。

## [1.0.0] - 2026-12-20

### 新增

- 全局聊天模型预算闸门：包装 AstrBot 所有聊天 Provider 的 `text_chat` / `text_chat_stream`，覆盖主 Agent、工具循环、上下文压缩、知识库、图片描述以及插件调用 LLM。
- 每日预算模式：默认上限 4000 万 token，按 `daily_reset_time` 每日重置；首次安装读取 AstrBot 的 `chat_request_stats` 当天基线，不会清零当天用量。
- 资源节省模式：分时段停用（多段、跨午夜）与达到每日上限百分比后暂停若干小时，到点自动恢复；阈值每周期只触发一次。
- 临时停用模式：手动勾选后停用 `manual_pause_hours` 小时，到点自动恢复；到期不重复停用，改小时数或取消再勾可重新停用。
- 报错熔断模式：识别 400/402/403/429 及额度、限流、权限关键词；触发后停用可调分钟数，到点放行下一次真实调用探测，仍报错继续停，调用成功才解除。
- 报错通知：先发当前会话，再试当前 bot 管理员私聊，再切换同适配器类型、运行中的其它 bot 给 `admins_id` 发私聊，最多切换可调数量；全部失败写 CRITICAL 红色日志。
- 查看限制指令：仅管理员可用，自动跟随 AstrBot 管理员识别；显示模式、今日用量/上限/百分比/剩余、重置时间、状态、拦截次数、来源 Top3、模型 Top1、已挂载 Provider 数与统计来源。
- 可选按来源每日限额：只拦超过单独限额的来源，其他来源继续。
- 配置页分组折叠：总开关与模式、每日预算、资源节省、临时停用、按来源限额（可选）、报错熔断、提示与冷却。
- 状态持久化：原子写 `data/plugin_data/astrbot_plugin_llm_budget_guard/state.json`；数据库每 60 秒对账，状态损坏时从数据库重建。
- 拦截提示模板与同会话冷却；模板支持 `{reason}`、`{resume}`、`{used}`、`{limit}`、`{remaining}`。
- 启动自检：记录挂载 Provider 类数与覆盖的聊天 Provider 实例数、数据库可读性；包装层内部异常放行并记日志。
- 报错熔断并发失败不重复延长停用或重复通知；系统级异常不参与熔断；支持 `HTTP/1.1 429` 形式的状态码识别。

### 变更

- 「全局停用」更名为「临时停用（手动）」，明确它不是永久关闭。
- 「资源节省」明确分为分时段停用与阈值暂停，不再使用含义模糊的描述。
- 取消短时爆发保护；所有暂停都有上限或自动恢复。
- 配置保存由 AstrBot 热重载，包装层可重入，不重复包裹、不漏拦。

### 文档

- README 增加「为什么做这个插件」、模式说明、分组配置表、报错通知链路、安装与装完先验。
- metadata 写明核心作用与默认行为。
- CHANGELOG 按 Keep a Changelog + SemVer 维护。

### 验证

- 单元测试 43 条全部通过：RAN 43 / PASS 43 / FAIL 0 / ERR 0。
- 真实 AstrBot 4.30.5 导入：Provider 包装 3 个真实聊天 Provider 类，`text_chat` / `text_chat_stream` 标记存在，卸载后原函数还原。
- 真实 `AstrBotConfig` 加载分组 schema 无告警，默认模式为每日预算 + 报错熔断。
- 只读连接真实 `chat_request_stats` 查询成功，当前周期汇总与按来源 Top 数据可读。
- 主实例实测：AstrBot 4.30.5 加载后覆盖 2 个 Provider 类、16 个聊天 Provider 实例；每日预算触发后拦截模型调用，指令仍可用，状态跨重启保留。
