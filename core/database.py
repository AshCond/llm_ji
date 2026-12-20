"""Read-only helpers for AstrBot's chat usage ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .settings import normalize_source_key


@dataclass
class UsageSnapshot:
    total: int = 0
    sources: dict[str, int] = field(default_factory=dict)
    top_sources: list[tuple[str, int]] = field(default_factory=list)
    top_models: list[tuple[str, int]] = field(default_factory=list)
    record_count: int = 0


async def fetch_period_usage(db: Any, start_utc_naive: datetime) -> UsageSnapshot:
    """Sum tokens for the current budget period from chat_request_stats.

    The underlying table stores UTC naive timestamps (verified on AstrBot
    4.30.5), so the caller passes a UTC naive period start.
    """

    from sqlalchemy import desc, func, select

    from astrbot.core.db.po import ChatRequestStat

    token_expr = (
        func.coalesce(ChatRequestStat.token_input_other, 0)
        + func.coalesce(ChatRequestStat.token_input_cached, 0)
        + func.coalesce(ChatRequestStat.token_output, 0)
    )
    source_stmt = (
        select(
            ChatRequestStat.plugin_id,
            func.count().label("records"),
            func.coalesce(func.sum(token_expr), 0).label("tokens"),
        )
        .where(ChatRequestStat.created_at >= start_utc_naive)
        .group_by(ChatRequestStat.plugin_id)
    )
    model_stmt = (
        select(
            ChatRequestStat.provider_model,
            func.coalesce(func.sum(token_expr), 0).label("tokens"),
        )
        .where(ChatRequestStat.created_at >= start_utc_naive)
        .group_by(ChatRequestStat.provider_model)
        .order_by(desc("tokens"))
        .limit(1)
    )

    snapshot = UsageSnapshot()
    async with db.get_db() as session:
        rows = (await session.execute(source_stmt)).all()
        model_rows = (await session.execute(model_stmt)).all()

    for row in rows:
        plugin_id = row[0]
        record_count = int(row[1] or 0)
        tokens = int(row[2] or 0)
        key = normalize_source_key(plugin_id)
        snapshot.sources[key] = snapshot.sources.get(key, 0) + tokens
        snapshot.total += tokens
        snapshot.record_count += record_count
    snapshot.top_sources = sorted(
        snapshot.sources.items(), key=lambda item: item[1], reverse=True
    )
    for row in model_rows:
        model = str(row[0] or "未知模型")
        snapshot.top_models.append((model, int(row[1] or 0)))
    return snapshot
