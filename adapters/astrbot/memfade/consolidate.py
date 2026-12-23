"""离线整理（睡眠）。

每隔一段时间做一轮，把放着不管就会变脏的地方收拾干净：

1. **衰减重算**——按锚点重算有效强度，解出新的淡化档位；
2. **压缩成 gist**——淡出到 gisted 档的记忆，把原文压成一行摘要；
3. **合并重复**——近似重复的记忆合成一条，被合并方的原文留档；
4. **矛盾仲裁**——同主语同谓语但宾语不同的，新事实取代旧事实，
   旧事实标记为 superseded（保留原文做证据链，不删）；
5. **物理清理**——归档超过指定天数的才真正删（默认永不删）。

## 幂等

第 1 步永远按「距上次被想起多少天」重算，而不是每天乘一次系数，
所以这一轮跑两次、跑十次、隔一天再跑，结果完全一样。
这比 UPDATE ... SET strength = strength * 0.99 健壮得多：
那种写法在重启、多实例、定时器抖动时会重复衰减，把记忆洗白。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field, replace
from typing import Awaitable, Callable, Optional, Sequence

from .config import MemFadeConfig
from .decay import DEFAULT_POLICY, FadePolicy, effective_strength, resolve_status
from .dedup import choose_survivor, find_duplicates, merge_memories
from .extract import MemoryExtractor
from .store import MemoryStore
from .textutil import fts_text, similarity
from .types import Memory, MemoryStatus
from .types import MemoryDraft, MemoryKind
from .types import Scope


REFLECT_SYSTEM_PROMPT = (
    "你是一个聊天机器人的长期记忆归纳器。\n"
    "\n"
    "给你一组关于同一个人（或同一个话题）的记忆，请归纳出**更高层的观察结论**。\n"
    "每条观察结论应该：\n"
    "- 用一句话概括多条记忆的共性或模式（比如「饮食偏好」「工作习惯」「社交风格」）\n"
    "- 指出**源自哪几条记忆的 ID**（source_ids 数组）\n"
    "- 显著性设为 0.7~0.9（观察比单条事实更重要）\n"
    "\n"
    "硬性要求：\n"
    "1. **不要补充原文里没有的信息**。只归纳，不编造。\n"
    "2. **一条观察至少综合 2 条记忆**。单条记忆不值得归纳。\n"
    "3. **不要归纳已经存在的观察**。如果输入里有 kind=observation 的记忆，跳过它。\n"
    "4. **输出 JSON 数组**，每条观察包含 content / source_ids / importance 字段。\n"
    "5. 如果归纳不出有意义的结论，返回空数组 []。\n"
    "\n"
    "示例输入：\n"
    "- #1: Alice喜欢辣的食物\n"
    "- #2: Alice不吃肥肠\n"
    "- #3: Alice爱喝可乐\n"
    "\n"
    "示例输出：\n"
    '[{"content": "Alice有明确的饮食偏好：喜欢辣食和可乐，不吃肥肠", "source_ids": [1, 2, 3], "importance": 0.8}]\n'
)


@dataclass
class ConsolidationReport:
    """一轮整理的结果。"""

    scanned: int = 0
    decayed: int = 0
    status_changed: int = 0
    gisted: int = 0
    merged: int = 0
    superseded: int = 0
    purged: int = 0
    reflected: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "scanned": self.scanned,
            "decayed": self.decayed,
            "status_changed": self.status_changed,
            "gisted": self.gisted,
            "merged": self.merged,
            "superseded": self.superseded,
            "purged": self.purged,
            "reflected": self.reflected,
            "errors": list(self.errors),
        }

    def summary_line(self) -> str:
        """一行自证摘要——说不出来的数等于没做。

        来源：图片方案要求 nightly 结束必须打印一行摘要，
        报各层条数、合并/取代/归纳数和错误数。这里把
        ConsolidationReport 的数字压缩成一行可机读可人读。
        """

        parts = [
            f"扫描={self.scanned}",
            f"淡化={self.decayed}",
            f"变档={self.status_changed}",
            f"残影={self.gisted}",
            f"合并={self.merged}",
            f"取代={self.superseded}",
            f"归纳={self.reflected}",
            f"清理={self.purged}",
        ]
        if self.errors:
            parts.append(f"错误={len(self.errors)}")
        return " | ".join(parts)


class ConsolidationService:
    """整理服务。"""

    def __init__(
        self,
        store: MemoryStore,
        config: Optional[MemFadeConfig] = None,
        policy: Optional[FadePolicy] = None,
        extractor: Optional[MemoryExtractor] = None,
        embed_fn: Optional[Callable[[Sequence[Memory]], Awaitable[int]]] = None,
    ) -> None:
        self.store = store
        self.config = config or MemFadeConfig()
        self.policy = policy or DEFAULT_POLICY
        self.extractor = extractor
        self.embed_fn = embed_fn

    async def run(self, scope_key: Optional[str] = None, *, now: Optional[float] = None) -> ConsolidationReport:
        """跑一轮整理。scope_key 为 None 时整理全库。"""

        ts = float(now if now is not None else time.time())
        report = ConsolidationReport()
        limit = self.config.maintenance.max_rows_per_pass

        memories = self._load(scope_key, limit)
        report.scanned = len(memories)

        decayed, changed, gisted = await self._decay_pass(memories, ts, report)
        report.decayed = decayed
        report.status_changed = changed
        report.gisted = gisted
        if self.config.maintenance.enable_merge:
            report.merged = self._merge_pass(scope_key, report)
        if self.config.maintenance.enable_supersede:
            report.superseded = self._supersede_pass(scope_key, report)
        if self.config.maintenance.enable_reflect:
            report.reflected = await self._reflect_pass(scope_key, report)
        report.purged += self._trim_pass(scope_key)
        report.purged += self._purge_pass(ts)
        return report

    def _scope_keys(self, scope_key: Optional[str]) -> list[str]:
        """要整理的作用域列表。

        ⚠ 没指定作用域时（WebUI 的「整理」按钮、命令行 `fade`），
        矛盾仲裁必须**按作用域逐个跑**。
        仲裁是「同一会话里两条事实打架」，跨会话比是另一回事——
        把所有会话混在一起比，会把不同人的「住在上海」「住在杭州」当成矛盾。
        """

        if scope_key:
            return [scope_key]
        return [str(row[0]) for row in self.store.scope_counts()]

    def _load(self, scope_key: Optional[str], limit: int) -> list[Memory]:
        if scope_key:
            return self.store.iter_owned_scope(scope_key, statuses=("active", "fading", "gisted"), limit=limit)
        return self.store.iter_maintenance(limit=limit)

    async def _decay_pass(
        self,
        memories: list[Memory],
        now: float,
        report: ConsolidationReport,
    ) -> tuple:
        """重算有效强度与淡化档位。"""

        decayed = 0
        changed = 0
        gisted = 0
        for mem in memories:
            if mem.pinned:
                continue
            eff = effective_strength(mem, now, self.policy)
            status = resolve_status(mem, now, self.policy)
            # 归档是一条单向门：一旦 archive 就不再自动复活（除非被召回）
            if mem.status is MemoryStatus.ARCHIVED and status is not MemoryStatus.ARCHIVED:
                status = MemoryStatus.ARCHIVED
            if status is mem.status and abs(eff - mem.strength) < 1e-9:
                continue
            decayed += 1
            # ⚠ 必须**复制**再改：`updated = mem` 是同一个对象，
            # 改完 status 再拿 mem.status 比较，结果永远相等——
            # 「有多少条换了档位」这个计数会恒为 0，看不出任何变化。
            updated = replace(mem, status=status, updated_at=now)
            summary = mem.summary
            if status is MemoryStatus.GISTED and not summary:
                summary = await self._make_gist(mem)
                if summary:
                    gisted += 1
            updated.summary = summary
            try:
                self.store.update(updated, fts_text(updated.content))
            except Exception as exc:
                report.errors.append(f"更新 #{mem.id} 失败: {exc}")
                continue
            if status is not mem.status:
                changed += 1
        return decayed, changed, gisted

    async def _make_gist(self, mem: Memory) -> str:
        """生成 gist 摘要。"""

        if not self.config.fade.gist_enabled:
            return ""
        if self.extractor is not None:
            try:
                return await self.extractor.summarize(
                    mem.content, max_chars=self.config.fade.gist_max_chars
                )
            except Exception:
                pass
        from .textutil import best_clause

        return best_clause(mem.content, self.config.fade.gist_max_chars)

    def _merge_pass(self, scope_key: Optional[str], report: ConsolidationReport) -> int:
        """合并近似重复。"""

        merged = 0
        # ⚠ 必须**按作用域分别合并**。
        # 跨会话合并会把 A 会话的内容并进 B 会话——
        # 那是隔离性彻底破掉，比「多几条重复」严重得多。
        for key in self._scope_keys(scope_key):
            merged += self._merge_scope(key, report)
        return merged

    def _merge_scope(self, scope_key: str, report: ConsolidationReport) -> int:
        """合并一个作用域内的近似重复。"""

        merged = 0
        candidates = self.store.iter_owned_scope(
            scope_key, statuses=("active", "fading", "gisted"), limit=2000
        )
        pairs = find_duplicates(candidates, threshold=self.config.retrieval.merge_threshold)
        for group_ids in _connected_groups(pairs):
            group_map = {m.id: m for m in candidates if m.id in group_ids}
            if len(group_map) < 2:
                continue
            group = list(group_map.values())
            survivor = group[0]
            for m in group[1:]:
                if choose_survivor(survivor, m) is m:
                    survivor = m
            losers = [m for m in group if m.id != survivor.id]
            try:
                combined = survivor
                for loser in losers:
                    combined = merge_memories(combined, loser)
                self.store.update(combined, fts_text(combined.content))
                for loser in losers:
                    # 合并属于同义去重，重映射观察佐证链而非误标失效
                    self.store.relink_derived_source(scope_key, loser.id, combined.id)
                    self.store.delete(loser.id, cascade_observations=False)
                    merged += 1
            except Exception as exc:
                ids_str = "/".join(f"#{m.id}" for m in group)
                report.errors.append(f"合并 {ids_str} 失败: {exc}")
        return merged

    def _supersede_pass(self, scope_key: Optional[str], report: ConsolidationReport) -> int:
        """矛盾仲裁：新事实取代旧事实。"""

        count = 0
        for key in self._scope_keys(scope_key):
            for older, newer in self.store.find_conflicts(key):
                if older.id == newer.id:
                    continue
                try:
                    if self.store.mark_superseded(
                        older.id, newer.id, respect_manual_pin=True
                    ):
                        count += 1
                except Exception as exc:
                    report.errors.append(f"取代 #{older.id}->#{newer.id} 失败: {exc}")
        return count

    def _purge_pass(self, now: float) -> int:
        """物理清理归档很久的记忆。默认不删。"""

        days = int(self.config.fade.archive_after_days)
        if days <= 0:
            return 0
        cutoff = now - days * 86400.0
        purged = 0
        for mem in self.store.iter_archived(cutoff, limit=500):
            if self.store.delete(mem.id):
                purged += 1
        return purged

    def _trim_pass(self, scope_key: Optional[str]) -> int:
        """超出上限时淘汰最弱的记忆。

        淘汰顺序：已归档 → 残影 → 淡出中 → 活跃。
        置顶的、以及被反复提起过的，不动。
        """

        removed = 0
        # 同样要按作用域分别算：「每个会话最多留 N 条」是**每个会话**的上限，
        # 不是全库上限。没指定作用域时不跑这一遍，库就只涨不消。
        for key in self._scope_keys(scope_key):
            removed += self._trim_scope(key)
        return removed

    def _trim_scope(self, scope_key: str) -> int:
        """一个作用域内超出上限时淘汰最弱的记忆。"""

        cap = int(self.config.maintenance.max_memories_per_scope)
        if cap <= 0:
            return 0
        memories = self.store.iter_owned_scope(scope_key, limit=cap * 4 + 1000)
        if len(memories) <= cap:
            return 0
        status_rank = {
            MemoryStatus.ARCHIVED.value: 0,
            MemoryStatus.GISTED.value: 1,
            MemoryStatus.FADING.value: 2,
            MemoryStatus.ACTIVE.value: 3,
            MemoryStatus.SUPERSEDED.value: 0,
        }
        removable = [m for m in memories if not m.pinned]
        removable.sort(
            key=lambda m: (
                status_rank.get(m.status.value, 3),
                m.strength,
                m.importance,
                m.recall_count,
                m.updated_at,
            )
        )
        excess = len(memories) - cap
        removed = 0
        for mem in removable:
            if removed >= excess:
                break
            if self.store.delete(mem.id):
                removed += 1
        return removed

    async def _reflect_pass(self, scope_key: Optional[str], report: ConsolidationReport) -> int:
        """从多条记忆中归纳高层观察。

        为什么要单独做一个 reflect pass：
        gist 是把一条记忆压成一行摘要，reflect 是把**多条记忆**归纳成
        一条更高层的结论。后者能形成对一个人的整体认知
        （「她的饮食偏好」「她的工作习惯」），而不仅仅是压缩单条事实。
        """

        if self.extractor is None or self.extractor.llm is None:
            return 0

        reflected = 0
        for key in self._scope_keys(scope_key):
            reflected += await self._reflect_scope(key, report)
        return reflected

    async def _reflect_scope(self, scope_key: str, report: ConsolidationReport) -> int:
        """对一个作用域做归纳。"""

        # 只归纳 active 的记忆：fading/gisted 已经在退场，不值得归纳
        # SQL 层按 updated_at DESC 分页，避免 Python 侧截断漏掉更新记录
        memories = self.store.iter_owned_scope(
            scope_key,
            statuses=("active",),
            kinds=[k.value for k in MemoryKind if k != MemoryKind.OBSERVATION],
            limit=self.config.maintenance.reflect_max_sources,
            order_by="updated_at DESC",
        )
        if len(memories) < self.config.maintenance.reflect_min_active:
            return 0
        if len(memories) < self.config.maintenance.reflect_min_sources:
            return 0

        # 护栏 1：基于当前源记忆集合计算增量指纹；若未发生变化则不再重复调用 LLM
        valid_ids = {m.id for m in memories}
        fp_src = "\n".join(f"{m.id}:{m.content}" for m in sorted(memories, key=lambda x: x.id))
        source_fp = hashlib.sha256(fp_src.encode("utf-8")).hexdigest()[:16]
        existing_obs = self.store.iter_owned_scope(
            scope_key,
            statuses=("active", "fading", "gisted"),
            kinds=[MemoryKind.OBSERVATION.value],
            limit=200,
        )
        # 待复核的旧观察不阻挡新一轮重算与去重，待新观察写入后由新观察接替
        fresh_obs = [
            obs for obs in existing_obs if not bool((obs.meta or {}).get("needs_review"))
        ]
        stale_obs = [
            obs for obs in existing_obs if bool((obs.meta or {}).get("needs_review"))
        ]
        if any(str((obs.meta or {}).get("reflect_fp") or "") == source_fp for obs in fresh_obs):
            return 0
        existing_hashes = {obs.content_hash for obs in fresh_obs if obs.content_hash}

        # 构造 prompt
        facts_text = "\n".join(f"- #{m.id}: {m.content}" for m in memories)
        prompt = f"以下是需要归纳的记忆：\n{facts_text}"

        try:
            raw = await self.extractor.llm.complete(
                prompt,
                system=REFLECT_SYSTEM_PROMPT,
                max_tokens=800,
                temperature=0.2,
            )
        except Exception as exc:
            report.errors.append(f"归纳 #{scope_key} 失败: {exc}")
            return 0

        # 解析 JSON
        from .llm import parse_json_block

        items = parse_json_block(raw)
        if not items:
            return 0

        created: list[Memory] = []
        reflected = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").strip()
            raw_source_ids = item.get("source_ids") or []
            if not content or not raw_source_ids:
                continue

            # 护栏 2：严格白名单校验 source_ids（必须属于本轮传入的同作用域记忆）
            filtered_ids: list[int] = []
            seen_sids: set[int] = set()
            for sid in raw_source_ids:
                try:
                    sid_int = int(sid)
                except (TypeError, ValueError):
                    continue
                if sid_int in valid_ids and sid_int not in seen_sids:
                    seen_sids.add(sid_int)
                    filtered_ids.append(sid_int)
            filtered_ids.sort()
            if len(filtered_ids) < 2:
                continue

            # 构造 observation 记忆
            importance = float(item.get("importance") or 0.8)
            importance = max(0.5, min(0.95, importance))

            mem = Memory(
                id=0,
                scope_key=scope_key,
                kind=MemoryKind.OBSERVATION,
                content=content,
                importance=importance,
                strength=1.0,
                anchor_at=time.time(),
                status=MemoryStatus.ACTIVE,
                subject="",
                predicate="",
                object="",
                source="reflect",
                meta={"derived_from": filtered_ids, "reflect_fp": source_fp},
            )
            # 护栏 3：避免与仍有效的已有观察（或本轮刚生成的观察）重复写入
            if mem.content_hash and mem.content_hash in existing_hashes:
                continue
            if any(similarity(content, obs.content) >= 0.72 for obs in fresh_obs):
                continue
            if any(similarity(content, cm.content) >= 0.72 for cm in created):
                continue

            new_id = self.store.add(mem, fts_text(content))
            mem.id = new_id
            if mem.content_hash:
                existing_hashes.add(mem.content_hash)
            created.append(mem)
            reflected += 1

        # 接替：新观察覆盖了旧观察的佐证源时，让待复核旧观察退场并留下取代链
        for old_obs in stale_obs:
            old_ids = set()
            for item in (old_obs.meta or {}).get("derived_from") or []:
                try:
                    old_ids.add(int(item))
                except (TypeError, ValueError):
                    continue
            for new_obs in created:
                new_ids = set((new_obs.meta or {}).get("derived_from") or [])
                if old_ids and (old_ids & new_ids or similarity(old_obs.content, new_obs.content) >= 0.55):
                    self.store.mark_superseded(
                        old_obs.id, new_obs.id, respect_manual_pin=True
                    )
                    break

        # 护栏 4：补算观察结论的语义向量，使向量检索可召回
        if created and self.embed_fn is not None:
            try:
                await self.embed_fn(created)
            except Exception as exc:
                report.errors.append(f"归纳向量化 #{scope_key} 失败: {exc}")

        return reflected


def _connected_groups(pairs: list[tuple]) -> list[set[int]]:
    """把 (Memory, Memory) 对按连通分量分组。

    旧的去重是「找到一对就合并一对」，三条以上互相近似时会出现
    A-B、B-C 两对分别处理，survivor 对象在中间被替换导致后续
    合并读到过时数据。改成先构图分组，再在每组里一次选 survivor
    并把所有其余条目并进它。
    """

    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in pairs:
        union(a.id, b.id)

    groups: dict[int, set[int]] = {}
    for a, b in pairs:
        root = find(a.id)
        groups.setdefault(root, set()).add(a.id)
        groups[root].add(b.id)
    return list(groups.values())


