"""MaiBot 聊天命令实现（回执全部隔离，不进对话上下文）。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from memfade import MemoryDraft, MemoryKind, check_remember_request
from memfade.textutil import split_repair_request

if TYPE_CHECKING:
    from plugin import MemFadePlugin


async def _reply(plugin: "MemFadePlugin", text: str, stream_id: str) -> None:
    await plugin.ctx.send.text(
        text,
        stream_id,
        storage_message=False,
        sync_to_maisaka_history=False,
    )


async def handle_cmd_memory(plugin: "MemFadePlugin", **kwargs: Any) -> tuple:
    """处理 /记忆 与 /memory 命令。"""

    stream_id = str(kwargs.get("stream_id") or "")
    groups = kwargs.get("matched_groups")
    groups = groups if isinstance(groups, dict) else {}
    action = str(groups.get("action") or "").strip()
    query = str(groups.get("query") or "").strip()
    engine = plugin._engine
    if engine is None:
        return False, "记忆引擎还没准备好", 2

    scope = plugin._scope_from_kwargs(kwargs)
    if action in ("整理", "maintain"):
        report = await engine.consolidate(scope)
        await _reply(
            plugin,
            f"整理完成：扫描 {report.scanned} 条，淡出 {report.decayed} 条，"
            f"合并 {report.merged} 条，取代 {report.superseded} 条。",
            stream_id,
        )
        return True, "整理完成", 2

    if action in ("清空", "clear", "wipe"):
        if query not in ("确认", "confirm", "确定", "yes"):
            await _reply(
                plugin,
                "清空记忆是不可逆的。要清空这个会话的全部记忆，请发：/记忆 清空 确认",
                stream_id,
            )
            return True, "等待确认", 2
        cleared = engine.clear_scope(scope)
        await _reply(plugin, "这个会话的记忆已清空（%d 条）。" % cleared, stream_id)
        return True, "已清空", 2

    if action in ("接管", "takeover", "体检", "check"):
        lines = ["记忆板块现状：", "· memfade（本插件）：长期记忆的主板，已就绪"]
        conflicts = []
        probes = (
            ("a_memorix.integration.enable_memory_query_tool", "模型能检索旧记忆库"),
            ("a_memorix.integration.person_fact_writeback_enabled", "旧系统自动抽取人物事实"),
            ("a_memorix.integration.chat_summary_writeback_enabled", "旧系统自动写回聊天摘要"),
            ("a_memorix.integration.enable_person_profile_injection", "旧画像注入对话"),
            ("a_memorix.integration.heuristic_memory_recall_enabled", "旧系统「自然拉起」旧记忆"),
        )
        for key, why in probes:
            try:
                value = await plugin.ctx.config.get(key, False)
            except Exception:
                continue
            if value:
                conflicts.append((key, why))
        if conflicts:
            lines.append("· 宿主还有一套旧的长期记忆系统在跑：")
            for key, why in conflicts:
                lines.append("    - %s（%s）" % (key, why))
            lines.append(
                "  退场：把上面几项改成 false，"
                "并跑插件目录的 tools/retire_legacy_memory.py 清掉旧数据。"
            )
        else:
            lines.append("· 宿主没有别的长期记忆系统在跑 —— 记忆只走 memfade 这条路。")
        await _reply(plugin, "\n".join(lines), stream_id)
        return True, "已返回记忆板块现状", 2

    if action in ("搜", "search"):
        vector = await engine.embed_query(query) if query else None
        hits = await engine.arecall(
            query, scope, top_k=8, query_vector=vector, require_match=True
        )
        if not hits:
            await _reply(plugin, "没找到相关的记忆。", stream_id)
            return True, "没找到相关记忆", 2
        lines = []
        for hit in hits:
            marker = "（已淡出）" if hit.tier == "echo" else ""
            lines.append(f"· {hit.memory.content}{marker}")
        await _reply(plugin, "记得这些：\n" + "\n".join(lines), stream_id)
        return True, f"找到 {len(hits)} 条记忆", 2

    if action in ("修正", "fix", "改"):
        old, new = split_repair_request(query)
        if not old or not new:
            await _reply(plugin, "要改哪条？照这个格式发：/记忆 修正 老内容 => 新内容", stream_id)
            return True, "格式不对", 2
        updated = await engine.repair(scope, old, new)
        if updated is None:
            await _reply(plugin, "没找到要改的那条记忆。", stream_id)
            return True, "没找到", 2
        previous = str((updated.meta or {}).get("previous_content") or "")
        await _reply(plugin, f"改好了：{previous}\n现在记的是：{updated.content}", stream_id)
        return True, "已修正", 2

    if action in ("置顶", "pin", "取消置顶", "unpin"):
        pinned = action in ("置顶", "pin")
        if not query:
            await _reply(plugin, "要置顶（或取消置顶）哪条？给点内容片段。", stream_id)
            return True, "缺少内容", 2
        vector = await engine.embed_query(query) if query else None
        hits = await engine.arecall(
            query, scope, top_k=5, query_vector=vector, require_match=True
        )
        if not hits:
            await _reply(plugin, "没找到相关的记忆。", stream_id)
            return True, "没找到相关记忆", 2
        target = hits[0].memory
        engine.pin(target.id, pinned=pinned)
        verb = "置顶了" if pinned else "取消置顶了"
        await _reply(plugin, f"{verb}：{target.content}", stream_id)
        return True, "已" + verb, 2

    stats = engine.stats(scope)
    by_status = stats.get("by_status") or {}
    await _reply(
        plugin,
        "这个会话目前记住了 {total} 条：活跃 {active} 条，淡出中 {fading} 条，"
        "已成摘要 {gisted} 条，已归档 {archived} 条。".format(
            total=stats.get("total", 0),
            active=by_status.get("active", 0),
            fading=by_status.get("fading", 0),
            gisted=by_status.get("gisted", 0),
            archived=by_status.get("archived", 0),
        ),
        stream_id,
    )
    try:
        ids = [mid for mid, _ in engine.store.recent(scope.key(), limit=8)]
        recent = sorted(
            engine.store.get_many(ids),
            key=lambda m: m.created_at,
            reverse=True,
        )
    except Exception:
        recent = []
    if recent:
        lines = ["最近记下的："]
        for mem in recent:
            marker = "（已淡出）" if mem.status.value != "active" else ""
            lines.append(f"· {mem.content}{marker}")
            quote = str((mem.meta or {}).get("quote") or "").strip()
            if quote:
                lines.append(f"  依据：{quote}")
        await _reply(plugin, "\n".join(lines), stream_id)
    return True, "已返回记忆统计", 2


async def handle_cmd_remember(plugin: "MemFadePlugin", self_names_list: list[str], **kwargs: Any) -> tuple:
    """处理 /记住 与 /remember 命令。"""

    stream_id = str(kwargs.get("stream_id") or "")
    groups = kwargs.get("matched_groups")
    groups = groups if isinstance(groups, dict) else {}
    content = str(groups.get("content") or "").strip()
    engine = plugin._engine
    if engine is None or not content:
        return False, "没听清要记住什么", 2
    scope = plugin._scope_from_kwargs(kwargs)
    verdict = check_remember_request(
        MemoryDraft(content=content, kind=MemoryKind.SEMANTIC, importance=0.95),
        focus_subjects=(),
        self_names=self_names_list,
    )
    if verdict.action == "drop":
        await _reply(plugin, "这个记不住：%s。" % verdict.reason, stream_id)
        return True, "没记下来", 2
    draft = MemoryDraft(
        content=content,
        kind=MemoryKind.SEMANTIC,
        importance=0.95,
        cross_scope=bool(plugin.config.memory.cross_session),
        source="command",
    )
    memories = engine.remember_atomic(draft, scope)
    await engine.embed_memories(memories)
    written = [m.content for m in memories]
    if not written:
        return False, "没记下来（可能被判定为不重要或重复）", 2
    if len(written) == 1:
        await _reply(plugin, f"记住了：{written[0]}", stream_id)
    else:
        await _reply(
            plugin,
            "记住了这 %d 件事：\n%s" % (len(written), "\n".join("- " + w for w in written)),
            stream_id,
        )
    return True, "已记住", 2


async def handle_cmd_forget(plugin: "MemFadePlugin", **kwargs: Any) -> tuple:
    """处理 /忘掉、/忘记 与 /forget 命令。"""

    stream_id = str(kwargs.get("stream_id") or "")
    groups = kwargs.get("matched_groups")
    groups = groups if isinstance(groups, dict) else {}
    content = str(groups.get("content") or "").strip()
    engine = plugin._engine
    if engine is None or not content:
        return False, "没听清要忘掉什么", 2
    scope = plugin._scope_from_kwargs(kwargs)
    vector = await engine.embed_query(content) if content else None
    hits = await engine.arecall(
        content, scope, top_k=5, query_vector=vector, require_match=True
    )
    if not hits:
        await _reply(plugin, "没找到要忘掉的记忆。", stream_id)
        return True, "没找到", 2
    target = hits[0].memory
    engine.forget(target.id)
    await _reply(plugin, f"忘掉了：{target.content}", stream_id)
    return True, "已忘掉", 2
