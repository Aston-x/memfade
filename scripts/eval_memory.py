"""memfade 中文长程记忆离线评测脚本。

纯离线确定性运行（Mock LLM + 确定性伪嵌入向量），零外部 API 依赖。
覆盖 8 大核心能力：
1. 多值偏好共存率（不误杀）
2. 单值互斥与极性翻转仲裁准确率
3. 手工置顶 / 观察 / 事件零误杀率
4. 观察归纳（reflect）防重复、幻觉源拦截与佐证级联失效闭环
5. 轻量有效期（valid_to / valid_from）回声层分流准确率
6. 会话严格隔离（跨会话零泄漏）
7. 淡化梯度与近期/高频回忆召回准确率
8. 向量矩阵缓存加速比与 Top-1 一致性

用法：
    python scripts/eval_memory.py
    python scripts/eval_memory.py --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from memfade.config import MemFadeConfig
from memfade.consolidate import ConsolidationService
from memfade.engine import MemoryEngine
from memfade.types import MemoryDraft, MemoryKind, MemoryStatus, Scope


class _ScriptedLLM:
    """按队列返回预设 JSON 的确定性假 LLM。"""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


class _FakeExtractor:
    def __init__(self, llm: _ScriptedLLM) -> None:
        self.llm = llm


def _det_vec(seed: int, dim: int = 128) -> list[float]:
    raw = [math.sin((seed + 1) * (i + 1) * 0.193) + math.cos((seed + 3) * (i + 2) * 0.071) for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


def _make_engine(tmp_dir: str, name: str) -> MemoryEngine:
    db_path = os.path.join(tmp_dir, f"{name}.db")
    cfg = MemFadeConfig.from_dict(
        {
            "storage": {"db_path": db_path, "enable_fts": True, "enable_vector": True},
            "extraction": {"min_importance": 0.3, "min_importance_episodic": 0.2},
            "maintenance": {"enable_reflect": True, "reflect_min_active": 3},
        }
    )
    return MemoryEngine(cfg, db_path=db_path)


async def run_eval() -> dict[str, Any]:
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="memfade_eval_") as tmp:
        # 1. 多值偏好共存（零误杀）
        eng = _make_engine(tmp, "multivalue")
        s1 = Scope(platform="tg", chat_type="private", chat_id="eval_u1")
        prefs = [
            ("Alice喜欢辣的食物", "Alice", "喜欢", "辣的食物"),
            ("Alice喜欢吃火锅", "Alice", "喜欢", "火锅"),
            ("Alice爱喝冰美式", "Alice", "爱喝", "冰美式"),
            ("Alice不吃肥肠", "", "", ""),
            ("Alice不吃香菜", "", "", ""),
            ("Alice喜欢养橘猫", "", "", ""),
        ]
        mems = [
            eng.remember(
                MemoryDraft(content=c, kind=MemoryKind.PREFERENCE, importance=0.8, subject=sb, predicate=p, object=o),
                s1,
            )
            for c, sb, p, o in prefs
        ]
        rep = await eng.consolidate(s1)
        alive = sum(1 for m in mems if eng.store.get(m.id).status == MemoryStatus.ACTIVE)
        results["multivalue_survival"] = {"passed": alive == len(prefs) and rep.superseded == 0, "alive": f"{alive}/{len(prefs)}"}
        eng.close()

        # 2. 单值互斥与极性翻转仲裁（含同前缀子地点、单边缺三元组、非否定词保护）
        eng = _make_engine(tmp, "conflict")
        c1_old = eng.remember(MemoryDraft(content="BotName住在北京朝阳区", kind=MemoryKind.SEMANTIC, importance=0.85), s1)
        c1_new = eng.remember(MemoryDraft(content="BotName住在北京海淀区", kind=MemoryKind.SEMANTIC, importance=0.85), s1)
        c2_old = eng.remember(MemoryDraft(content="Alice喜欢香菜", kind=MemoryKind.PREFERENCE, importance=0.85, subject="Alice", predicate="喜欢", object="香菜"), s1)
        c2_new = eng.remember(MemoryDraft(content="Alice不喜欢香菜", kind=MemoryKind.PREFERENCE, importance=0.85, subject="Alice", predicate="不喜欢", object="香菜"), s1)
        c3_a = eng.remember(MemoryDraft(content="Alice特别喜欢猫", kind=MemoryKind.PREFERENCE, importance=0.8), s1)
        c3_b = eng.remember(MemoryDraft(content="Alice喜欢非洲音乐", kind=MemoryKind.PREFERENCE, importance=0.8), s1)
        c4_old = eng.remember(MemoryDraft(content="Bob住在杭州", kind=MemoryKind.SEMANTIC, importance=0.85, subject="Bob", predicate="住在", object="杭州"), s1)
        c4_new = eng.remember(MemoryDraft(content="Bob住在上海", kind=MemoryKind.SEMANTIC, importance=0.85), s1)
        await eng.consolidate(s1)
        checks = [
            eng.store.get(c1_old.id).status == MemoryStatus.SUPERSEDED,
            eng.store.get(c1_new.id).status == MemoryStatus.ACTIVE,
            eng.store.get(c2_old.id).status == MemoryStatus.SUPERSEDED,
            eng.store.get(c2_new.id).status == MemoryStatus.ACTIVE,
            eng.store.get(c3_a.id).status == MemoryStatus.ACTIVE,
            eng.store.get(c3_b.id).status == MemoryStatus.ACTIVE,
            eng.store.get(c4_old.id).status == MemoryStatus.SUPERSEDED,
            eng.store.get(c4_new.id).status == MemoryStatus.ACTIVE,
        ]
        results["conflict_arbitration"] = {"passed": all(checks), "score": f"{sum(checks)}/{len(checks)}"}
        eng.close()

        # 3. 手工置顶 / 观察 / 事件零误杀
        eng = _make_engine(tmp, "protect")
        p_manual = eng.remember(MemoryDraft(content="Alice喜欢抹茶", kind=MemoryKind.PREFERENCE, importance=0.9, subject="Alice", predicate="喜欢", object="抹茶"), s1)
        eng.pin(p_manual.id)
        eng.remember(MemoryDraft(content="Alice不喜欢抹茶", kind=MemoryKind.PREFERENCE, importance=0.9, subject="Alice", predicate="不喜欢", object="抹茶"), s1)
        p_obs = eng.remember(MemoryDraft(content="Alice住在广州", kind=MemoryKind.OBSERVATION, importance=0.85), s1)
        p_ep1 = eng.remember(MemoryDraft(content="Alice昨天吃了牛肉面", kind=MemoryKind.EPISODIC, importance=0.5, subject="Alice", predicate="住在", object="牛肉面"), s1)
        p_ep2 = eng.remember(MemoryDraft(content="Alice今天吃了盖浇饭", kind=MemoryKind.EPISODIC, importance=0.5, subject="Alice", predicate="住在", object="盖浇饭"), s1)
        rep = await eng.consolidate(s1)
        ok_protect = (
            rep.superseded == 0
            and eng.store.get(p_manual.id).status == MemoryStatus.ACTIVE
            and eng.store.get(p_obs.id).status == MemoryStatus.ACTIVE
            and eng.store.get(p_ep1.id).status == MemoryStatus.ACTIVE
            and eng.store.get(p_ep2.id).status == MemoryStatus.ACTIVE
        )
        results["protection_zero_false_kill"] = {"passed": ok_protect}
        eng.close()

        # 4. 观察归纳防重复 + 幻觉源拦截 + 佐证级联失效与接替
        eng = _make_engine(tmp, "reflect_cascade")
        ids = [
            eng.remember(MemoryDraft(content=t, kind=MemoryKind.PREFERENCE, importance=0.8), s1).id
            for t in ("Alice爱吃辣食", "Alice爱喝可乐", "Alice不吃香菜", "Alice喜欢吃火锅")
        ]
        llm = _ScriptedLLM(
            [
                json.dumps([{"content": "Alice偏爱辣食与可乐，忌口香菜", "source_ids": [ids[0], ids[1], ids[2], 9999], "importance": 0.85}]),
                json.dumps([{"content": "Alice偏好转向清淡但仍爱喝可乐", "source_ids": [ids[0], ids[1], ids[2]], "importance": 0.85}]),
            ]
        )
        svc = ConsolidationService(eng.store, config=eng.config, extractor=_FakeExtractor(llm))
        r1 = await svc.run(s1.key())
        r2 = await svc.run(s1.key())  # 指纹未变，不得再次调用 LLM
        obs_list = [m for m in eng.store.iter_owned_scope(s1.key()) if m.kind == MemoryKind.OBSERVATION]
        obs1 = obs_list[0]
        hallucination_blocked = 9999 not in (obs1.meta.get("derived_from") or [])
        no_repeat_llm = (r1.reflected == 1 and r2.reflected == 0 and llm.calls == 1)
        eng.edit_memory(ids[0], content="Alice最近开始吃清淡食物")
        eng.forget(ids[2], hard=False)
        obs1_stale = eng.store.get(obs1.id)
        cascade_ok = bool(obs1_stale.meta.get("needs_review")) and obs1_stale.status == MemoryStatus.FADING
        r3 = await svc.run(s1.key())
        obs1_final = eng.store.get(obs1.id)
        replaced_ok = r3.reflected == 1 and obs1_final.status == MemoryStatus.SUPERSEDED and obs1_final.valid_to is not None
        results["reflect_and_cascade"] = {
            "passed": hallucination_blocked and no_repeat_llm and cascade_ok and replaced_ok,
            "hallucination_blocked": hallucination_blocked,
            "no_repeat_llm": no_repeat_llm,
            "cascade_ok": cascade_ok,
            "replaced_ok": replaced_ok,
        }
        eng.close()

        # 5. 轻量有效期分流
        eng = _make_engine(tmp, "validity")
        now = 1_800_000_000.0
        eng.remember(MemoryDraft(content="周六限定半价甜品券", kind=MemoryKind.SEMANTIC, importance=0.9, valid_to=now - 3600), s1, now=now - 7200)
        eng.remember(MemoryDraft(content="下周三音乐会门票预约", kind=MemoryKind.SEMANTIC, importance=0.9, valid_from=now + 86400 * 5), s1, now=now)
        hits = eng.recall("半价甜品券 音乐会门票预约", s1, now=now, top_k=10)
        ctx = eng.retriever.assemble(hits, now=now)
        results["validity_routing"] = {
            "passed": len(ctx.facts) == 0 and "有效期至" in ctx.text and "将于" in ctx.text,
            "facts": len(ctx.facts),
            "echoes": len(ctx.echoes),
        }
        eng.close()

        # 6. 会话严格隔离（零泄漏）
        eng = _make_engine(tmp, "isolation")
        s_priv = Scope(platform="tg", chat_type="private", chat_id="owner")
        s_grp = Scope(platform="tg", chat_type="group", chat_id="public_grp")
        eng.remember(MemoryDraft(content="主人银行卡密码提示在蓝色笔记本", kind=MemoryKind.SEMANTIC, importance=0.95), s_priv)
        eng.remember(MemoryDraft(content="群聊每周五晚打羽毛球", kind=MemoryKind.SEMANTIC, importance=0.8), s_grp)
        grp_ctx = eng.build_context("银行卡 密码 笔记本", s_grp, top_k=10)
        priv_ctx = eng.build_context("蓝色笔记本", s_priv, top_k=10)
        results["scope_isolation"] = {
            "passed": ("银行卡" not in grp_ctx.text) and ("蓝色笔记本" in priv_ctx.text),
        }
        eng.close()

        # 7. 淡化梯度
        eng = _make_engine(tmp, "fade")
        t0 = 1_800_000_000.0
        old_ep = eng.remember(MemoryDraft(content="早饭在地铁口买了煎饼果子", kind=MemoryKind.EPISODIC, importance=0.35), s1, now=t0 - 120 * 86400)
        new_fact = eng.remember(MemoryDraft(content="Alice对花生严重过敏", kind=MemoryKind.SEMANTIC, importance=0.95), s1, now=t0)
        await eng.consolidate(s1, now=t0)
        old_after = eng.store.get(old_ep.id)
        new_after = eng.store.get(new_fact.id)
        results["fade_gradient"] = {
            "passed": old_after.status != MemoryStatus.ACTIVE and new_after.status == MemoryStatus.ACTIVE,
            "old_status": old_after.status.value,
            "new_status": new_after.status.value,
        }
        eng.close()

        # 8. 向量矩阵缓存加速比（500 条 × 128 维）
        eng = _make_engine(tmp, "vec_bench")
        n_items = 500
        dim = 128
        for i in range(n_items):
            m = eng.remember(
                MemoryDraft(content=f"测试条目编号{i}关于城市生活记录", kind=MemoryKind.SEMANTIC, importance=0.6),
                s1,
                skip_dedup=True,
            )
            eng.store.set_embedding(m.id, _det_vec(i, dim), model="eval-128d")
        q_vec = _det_vec(237, dim)
        t_cold_start = time.perf_counter()
        cold_hits = eng.store.search_vector(q_vec, s1.key(), limit=5)
        t_cold_ms = (time.perf_counter() - t_cold_start) * 1000.0

        t_hot_start = time.perf_counter()
        hot_hits = None
        for _ in range(20):
            hot_hits = eng.store.search_vector(q_vec, s1.key(), limit=5)
        t_hot_ms = (time.perf_counter() - t_hot_start) * 1000.0 / 20.0
        speedup = round(t_cold_ms / max(t_hot_ms, 0.001), 1)
        results["vector_cache_bench"] = {
            "passed": bool(cold_hits and hot_hits and cold_hits[0][0] == hot_hits[0][0]),
            "items": n_items,
            "dim": dim,
            "cold_ms": round(t_cold_ms, 3),
            "hot_avg_ms": round(t_hot_ms, 3),
            "speedup_x": speedup,
        }
        eng.close()

    all_passed = all(v.get("passed") for v in results.values())
    return {"all_passed": all_passed, "total": len(results), "passed_count": sum(1 for v in results.values() if v.get("passed")), "checks": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="memfade 中文长程记忆离线评测")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出完整报告")
    args = parser.parse_args()
    summary = asyncio.run(run_eval())
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"memfade 评测总览：{summary['passed_count']}/{summary['total']} 通过")
        for name, detail in summary["checks"].items():
            mark = "PASS" if detail.get("passed") else "FAIL"
            extra = {k: v for k, v in detail.items() if k != "passed"}
            print(f"  [{mark}] {name}: {extra}")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
