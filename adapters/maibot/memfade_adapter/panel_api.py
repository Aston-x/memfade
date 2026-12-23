"""MaiBot WebUI / API 面板动作实现。"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List

from memfade import Scope
from memfade.decay import decay_curve
from memfade.types import MemoryKind

if TYPE_CHECKING:
    from plugin import MemFadePlugin


def busiest_scope_id(engine) -> str:
    """找记忆最多的那个会话——面板默认看它。"""

    best_key = ""
    best_count = 0
    try:
        rows = engine.store.scope_counts()
    except Exception:
        return ""
    for key, count in rows:
        if count > best_count:
            best_count = count
            best_key = key
    return best_key.split(":", 2)[-1] if best_key else ""


async def canonicalize_chunked(
    plugin: "MemFadePlugin", engine, items: List[str], depth: int = 0
) -> List[Dict[str, Any]]:
    """分批规范化；某批失败就拆成两半再试。"""

    out: List[Dict[str, Any]] = []
    chunk_size = 10 if depth == 0 else 5
    for start in range(0, len(items), chunk_size):
        chunk = items[start : start + chunk_size]
        try:
            out.extend(await engine.extractor.canonicalize(chunk))
        except Exception as exc:
            if len(chunk) > 1 and depth < 3:
                mid = len(chunk) // 2
                out.extend(await canonicalize_chunked(plugin, engine, chunk[:mid], depth + 1))
                out.extend(await canonicalize_chunked(plugin, engine, chunk[mid:], depth + 1))
                continue
            plugin.ctx.logger.warning("[memfade] 规范化这批失败：%s", exc)
            for text in chunk:
                out.append({"content": text, "subject": "", "predicate": "", "object": ""})
    return out


async def api_stats(plugin: "MemFadePlugin") -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"enabled": False, "total": 0, "by_status": {}}
    stats = engine.stats()
    stats["enabled"] = bool(plugin.config.plugin.enabled)
    stats["db_path"] = engine.store.db_path
    stats["maintain_ticks"] = plugin._maintain_ticks
    stats["known_scopes"] = sorted(plugin._scopes)
    stats["buffered"] = {k: len(v) for k, v in plugin._buffer.items() if v}
    return stats


async def api_overview(plugin: "MemFadePlugin", limit: int = 20) -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"total": 0, "chart": [], "recent": [], "by_status": {}}
    counts = engine.store.status_counts()
    chart = [
        {"label": "活跃", "value": counts.get("active", 0)},
        {"label": "淡出中", "value": counts.get("fading", 0)},
        {"label": "已成摘要", "value": counts.get("gisted", 0)},
        {"label": "已归档", "value": counts.get("archived", 0)},
        {"label": "已被取代", "value": counts.get("superseded", 0)},
    ]
    recent = []
    for mem in engine.store.iter_all(limit=max(1, min(100, int(limit)))):
        recent.append(
            {
                "id": mem.id,
                "content": mem.content[:80],
                "kind": mem.kind.value,
                "status": mem.status.value,
                "importance": round(mem.importance, 2),
                "strength": round(engine.effective_strength(mem), 2),
                "recall_count": mem.recall_count,
                "scope": mem.scope_key,
                "quote": str((mem.meta or {}).get("quote") or "")[:120],
            }
        )
    return {
        "total": engine.store.count(),
        "by_status": counts,
        "chart": chart,
        "recent": recent,
        "maintain_ticks": plugin._maintain_ticks,
        "known_scopes": sorted(plugin._scopes),
        "buffered": {k: len(v) for k, v in plugin._buffer.items() if v},
        "buffered_total": sum(len(v) for v in plugin._buffer.values() if v),
    }


async def api_do_search(plugin: "MemFadePlugin", query: str = "", limit: int = 10) -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        plugin._last_search = []
        return {"count": 0}
    chat_id = busiest_scope_id(engine) or "webui"
    scope = Scope(platform="qq", chat_type="session", chat_id=chat_id)
    vector = await engine.embed_query(query, timeout=8.0) if query else None
    hits = await engine.arecall(
        query,
        scope,
        top_k=max(1, min(50, int(limit))),
        query_vector=vector,
        require_match=bool(query),
    )
    plugin._last_search = [
        {
            "content": hit.memory.content[:100],
            "kind": hit.memory.kind.value,
            "tier": hit.tier,
            "score": round(hit.score, 3),
            "importance": round(hit.memory.importance, 2),
            "strength": round(hit.strength_eff, 2),
        }
        for hit in hits
    ]
    return {"count": len(plugin._last_search)}


async def api_search(plugin: "MemFadePlugin", query: str = "", limit: int = 8) -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"results": []}
    scope = Scope(platform="qq", chat_type="private", chat_id="webui")
    vector = await engine.embed_query(query, timeout=8.0) if query else None
    hits = await engine.arecall(
        query,
        scope,
        top_k=max(1, min(20, int(limit))),
        query_vector=vector,
        require_match=bool(query),
    )
    return {
        "results": [
            {
                "content": hit.memory.content,
                "kind": hit.memory.kind.value,
                "status": hit.memory.status.value,
                "tier": hit.tier,
                "score": hit.score,
                "importance": hit.memory.importance,
                "strength": hit.strength_eff,
                "recall_count": hit.memory.recall_count,
            }
            for hit in hits
        ]
    }


async def api_consolidate(plugin: "MemFadePlugin") -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"error": "引擎未就绪"}
    report = await engine.consolidate()
    return report.as_dict()


async def api_selfcheck(plugin: "MemFadePlugin", query: str = "今天吃什么") -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    scope = Scope(platform="qq", chat_type="session", chat_id="selfcheck")
    latest = engine.store.iter_all(limit=1)
    if latest:
        scope = Scope.from_key(latest[0].scope_key)
    items = [
        {
            "item_type": "UserMessageItem",
            "meta": {
                "item_id": "selfcheck-user",
                "logical_turn_id": "selfcheck-turn",
                "timestamp": datetime.now().isoformat(),
            },
            "parts": [{"type": "text", "text": query}],
        }
    ]
    result = await plugin._inject_into_items(
        {"items": items, "item_schema_version": 1, "session_id": scope.chat_id},
        reinforce=False,
    )
    if result is None:
        return {"ok": True, "injected": False, "reason": "没有召回任何记忆"}
    modified = result["modified_kwargs"]
    injected = modified["items"][0]
    return {
        "ok": True,
        "injected": True,
        "item_count": len(modified["items"]),
        "item_schema_version": modified.get("item_schema_version"),
        "item": injected,
    }


async def api_extract_check(plugin: "MemFadePlugin", conversation: str = "") -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    sample = conversation or (
        "用户：我叫BotName，以后叫我小许就行\n"
        "机器人：好的，BotName，记住了\n"
        "用户：我最喜欢吃辣的东西，不吃香菜\n"
        "机器人：记住了"
    )
    messages = []
    for line in sample.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("用户："):
            messages.append({"role": "user", "content": line[3:].strip(), "speaker": "用户"})
        elif line.startswith("机器人："):
            messages.append({"role": "assistant", "content": line[4:].strip(), "speaker": "机器人"})
        elif "：" in line:
            speaker, _, content = line.partition("：")
            messages.append({"role": "user", "content": content.strip(), "speaker": speaker.strip()})
    try:
        try:
            result = await asyncio.wait_for(
                engine.extractor.extract(messages, source="selfcheck"), timeout=25.0
            )
        except asyncio.TimeoutError:
            return {
                "ok": True,
                "used_llm": False,
                "error": "",
                "note": "宿主 LLM 超过 25 秒没返回，本次没走 LLM（规则兜底可用）",
                "draft_count": 0,
                "drafts": [],
            }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "used_llm": result.used_llm,
        "error": result.error,
        "draft_count": len(result.drafts),
        "drafts": [
            {
                "content": d.content,
                "kind": d.kind.value,
                "importance": round(d.importance, 3),
                "subject": d.subject,
                "predicate": d.predicate,
                "object": d.object,
                "cross_scope": d.cross_scope,
            }
            for d in result.drafts
        ],
        "dropped": [{"content": content, "reason": reason} for content, reason in result.dropped],
    }


async def api_curve(days: int = 60) -> Dict[str, Any]:
    span = max(7, min(365, int(days)))
    curve = decay_curve(MemoryKind.EPISODIC, importance=0.4, recall_count=0, days=span)
    points = [{"day": i, "value": value} for i, value in enumerate(curve)]
    milestones = (7, 30, 90, 365)
    labels = {
        MemoryKind.EPISODIC: "事件",
        MemoryKind.SEMANTIC: "事实",
        MemoryKind.PREFERENCE: "喜好",
        MemoryKind.RELATION: "关系",
        MemoryKind.SKILL: "做法",
    }
    table = []
    for kind in (
        MemoryKind.EPISODIC,
        MemoryKind.SEMANTIC,
        MemoryKind.PREFERENCE,
        MemoryKind.RELATION,
        MemoryKind.SKILL,
    ):
        row = {"kind": labels.get(kind, kind.value)}
        for m in milestones:
            value = decay_curve(kind, importance=0.5, recall_count=0, days=m)
            row[f"d{m}"] = value[-1]
        table.append(row)
    return {"points": points, "table": table, "days": span}


async def api_canonicalize(plugin: "MemFadePlugin", facts: Any = None) -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    if isinstance(facts, str):
        try:
            facts = json.loads(facts)
        except json.JSONDecodeError:
            facts = [facts]
    items = [str(f).strip() for f in (facts or []) if str(f).strip()]
    if not items:
        return {"ok": True, "items": []}
    try:
        try:
            out = await asyncio.wait_for(
                canonicalize_chunked(plugin, engine, items), timeout=60.0
            )
        except asyncio.TimeoutError:
            return {"ok": False, "error": "宿主 LLM 超过 60 秒没返回，先看看宿主 LLM 通不通"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "items": out}


async def api_why(
    plugin: "MemFadePlugin", query: str = "", limit: int = 6, session_id: str = ""
) -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    chat_id = session_id or busiest_scope_id(engine) or "explain"
    scope = Scope(platform="qq", chat_type="session", chat_id=chat_id)
    try:
        vector = await engine.embed_query(query, timeout=8.0) if query else None
        rows = await asyncio.to_thread(
            engine.explain,
            query,
            scope,
            top_k=max(1, min(20, int(limit))),
            query_vector=vector,
        )
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    plugin._last_explain = rows
    return {"ok": True, "scope": scope.key(), "results": rows}


async def api_quality(plugin: "MemFadePlugin") -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    try:
        report = await asyncio.to_thread(engine.diagnose)
        return {"ok": True, "report": report}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def api_export(plugin: "MemFadePlugin", limit: int = 5000) -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    try:
        rows = await asyncio.to_thread(engine.export)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "count": len(rows), "memories": rows[: max(1, min(20000, int(limit)))]}


async def api_clear_scope(plugin: "MemFadePlugin") -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    try:
        scope = plugin._scope_from_kwargs({})
        cleared = engine.clear_scope(scope)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "cleared": cleared}


async def api_import(
    plugin: "MemFadePlugin", payload: str = "", scope_id: str = ""
) -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    text = (payload or "").strip()
    if not text:
        return {"ok": False, "error": "没有内容可导入"}
    try:
        data = json.loads(text)
    except Exception as exc:
        return {"ok": False, "error": "不是合法 JSON：%s" % exc}
    if isinstance(data, dict):
        items = data.get("memories") or data.get("rows") or []
    elif isinstance(data, list):
        items = data
    else:
        items = []
    if not items:
        return {"ok": False, "error": "JSON 里没有记忆条目"}
    try:
        scope = None
        target = (scope_id or "").strip()
        if target:
            scope = Scope(platform="qq", chat_type="session", chat_id=target)
        written = engine.import_memories(items, scope)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "written": len(written),
        "skipped": len(items) - len(written),
        "sample": [m.content for m in written[:5]],
    }


async def api_edit_memory(
    plugin: "MemFadePlugin", memory_id: str = "", content: str = "", quote: str = ""
) -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    try:
        mid = int(str(memory_id).strip())
    except Exception:
        return {"ok": False, "error": "记忆编号不对"}
    if mid <= 0:
        return {"ok": False, "error": "记忆编号不对"}
    old = engine.store.get(mid)
    if old is None:
        return {"ok": False, "error": "没有编号为 %d 的记忆" % mid}
    new_text = (content or "").strip()
    if not new_text:
        return {"ok": False, "error": "新内容是空的"}
    updated = engine.edit_memory(mid, content=new_text, quote=(quote or None))
    if updated is None:
        return {"ok": False, "error": "改写失败"}
    await engine.embed_memories([updated])
    return {
        "ok": True,
        "id": updated.id,
        "old": old.content,
        "content": updated.content,
        "quote": str((updated.meta or {}).get("quote") or ""),
    }


async def api_delete_memory(plugin: "MemFadePlugin", memory_id: str = "") -> Dict[str, Any]:
    engine = plugin._engine
    if engine is None:
        return {"ok": False, "error": "引擎未就绪"}
    try:
        mid = int(str(memory_id).strip())
    except Exception:
        return {"ok": False, "error": "记忆编号不对"}
    target = engine.store.get(mid)
    if target is None:
        return {"ok": False, "error": "没有编号为 %d 的记忆" % mid}
    engine.forget(mid, hard=True)
    return {"ok": True, "id": mid, "content": target.content}
