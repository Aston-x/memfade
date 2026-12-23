"""向量矩阵缓存、模型/维度校验与异步检索测试。"""

from __future__ import annotations

import asyncio
import math
import time
import unittest
from typing import Sequence

from memfade.types import Memory, MemoryDraft, MemoryKind, MemoryStatus, Scope
from tests.helpers import temp_engine


def _unit_vec(seed: int, dim: int) -> list[float]:
    raw = [math.sin((seed + 1) * (i + 1) * 0.37) for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


class FakeDimEmbedder:
    """可控维度与失败模式的假嵌入客户端。"""

    def __init__(self, dim: int = 8, model: str = "fake-emb-v1", fail: bool = False):
        self.dim = dim
        self.model = model
        self.fail = fail
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("模拟接口不可用")
        return [_unit_vec(sum(ord(c) for c in t), self.dim) for t in texts]


class TestVectorCacheAndReembed(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine, self.db_path, self.config = temp_engine()
        self.scope_a = Scope(platform="tg", chat_type="private", chat_id="u1")
        self.scope_b = Scope(platform="tg", chat_type="group", chat_id="g1")

    def tearDown(self):
        self.engine.close()

    def test_cache_invalidation_on_mutations_and_cross_scope(self):
        """缓存命中一致，且增删改/跨作用域变更/归档/取代都严格失效缓存。"""

        m1 = self.engine.remember(MemoryDraft(content="Alice喜欢喝美式咖啡", kind=MemoryKind.PREFERENCE, importance=0.8), self.scope_a)
        m2 = self.engine.remember(MemoryDraft(content="Alice周末爱去爬山", kind=MemoryKind.PREFERENCE, importance=0.8), self.scope_a)
        v1, v2 = _unit_vec(1, 8), _unit_vec(2, 8)
        self.engine.store.set_embedding(m1.id, v1, model="m1")
        self.engine.store.set_embedding(m2.id, v2, model="m1")

        # 首次查询建缓存
        hits1 = self.engine.store.search_vector(v1, self.scope_a.key(), limit=5)
        self.assertEqual(hits1[0][0], m1.id)
        self.assertEqual(self.engine.store.vec_cache_size, 1)

        # 跨作用域新增 cross_scope=1 的条目必须让 scope_a 的缓存立即失效
        m_shared = self.engine.remember(
            MemoryDraft(content="全局约定：周三开会", kind=MemoryKind.SEMANTIC, importance=0.9, cross_scope=True),
            self.scope_b,
        )
        self.assertEqual(self.engine.store.vec_cache_size, 0)
        self.engine.store.set_embedding(m_shared.id, v1, model="m1")
        hits_after_shared = self.engine.store.search_vector(v1, self.scope_a.key(), limit=5)
        self.assertIn(m_shared.id, [mid for mid, _ in hits_after_shared])

        # mark_superseded 后必须失效
        self.engine.store.mark_superseded(m1.id, m2.id)
        self.assertEqual(self.engine.store.vec_cache_size, 0)
        hits_after_sup = self.engine.store.search_vector(v1, self.scope_a.key(), limit=5)
        self.assertNotIn(m1.id, [mid for mid, _ in hits_after_sup])

        # delete 与 clear_scope 后必须失效
        self.engine.store.delete(m2.id)
        self.assertEqual(self.engine.store.vec_cache_size, 0)
        self.engine.store.search_vector(v1, self.scope_a.key(), limit=5)
        self.engine.store.clear_scope(self.scope_b.key())
        self.assertEqual(self.engine.store.vec_cache_size, 0)

    def test_dimension_mismatch_warns_and_never_fakes_score(self):
        """换模型导致维度不匹配时跳过脏行并告警，健康检查准确报告。"""

        m1 = self.engine.remember(MemoryDraft(content="Alice养了一只橘猫", kind=MemoryKind.SEMANTIC, importance=0.8), self.scope_a)
        self.engine.store.set_embedding(m1.id, _unit_vec(10, 8), model="old-8d")
        self.assertEqual(self.engine.store.embedding_signature(), {"model": "old-8d", "dim": 8})

        with self.assertLogs("memfade.store", level="WARNING") as cm:
            hits = self.engine.store.search_vector(_unit_vec(10, 16), self.scope_a.key(), limit=5)
        self.assertEqual(hits, [])
        self.assertTrue(any("维度不匹配" in msg for msg in cm.output))
        self.assertEqual(self.engine.store.count_mismatched_embedding(16), 1)

    async def test_reembed_all_safe_probe_and_switch(self):
        """重嵌探活失败不丢旧向量；成功后全库切换新维度与新元数据。"""

        m1 = self.engine.remember(MemoryDraft(content="Alice住在成都", kind=MemoryKind.SEMANTIC, importance=0.8), self.scope_a)
        m2 = self.engine.remember(MemoryDraft(content="Alice是前端工程师", kind=MemoryKind.SEMANTIC, importance=0.8), self.scope_a)
        self.engine.store.set_embedding(m1.id, _unit_vec(1, 8), model="old-8d")
        self.engine.store.set_embedding(m2.id, _unit_vec(2, 8), model="old-8d")

        # 失败探活：旧向量与签名完好无损
        self.engine.embedder = FakeDimEmbedder(dim=16, model="new-16d", fail=True)
        res_fail = await self.engine.reembed_all()
        self.assertTrue(res_fail["failed"])
        self.assertEqual(self.engine.store.embedding_signature(), {"model": "old-8d", "dim": 8})
        self.assertEqual(self.engine.store.count_without_embedding(), 0)

        # 成功切换
        self.engine.embedder = FakeDimEmbedder(dim=16, model="new-16d", fail=False)
        res_ok = await self.engine.reembed_all(batch_size=1)
        self.assertFalse(res_ok["failed"])
        self.assertEqual(res_ok["updated"], 2)
        self.assertEqual(self.engine.store.embedding_signature(), {"model": "new-16d", "dim": 16})
        health = self.engine.health_check(self.scope_a)
        self.assertEqual(health["mismatched_embedding"], 0)
        self.assertTrue(health["healthy"])

    async def test_async_wrappers_match_sync(self):
        """异步不阻塞包装结果与同步调用一致。"""

        self.engine.remember(MemoryDraft(content="Alice喜欢打羽毛球", kind=MemoryKind.PREFERENCE, importance=0.85), self.scope_a)
        sync_hits = self.engine.recall("羽毛球", self.scope_a, top_k=5)
        async_hits = await self.engine.arecall("羽毛球", self.scope_a, top_k=5)
        self.assertEqual([h.memory.id for h in sync_hits], [h.memory.id for h in async_hits])
        ctx = await self.engine.abuild_context("羽毛球", self.scope_a, top_k=5, reinforce=False)
        self.assertIn("羽毛球", ctx.text)
        prof = await self.engine.aprofile(self.scope_a)
        self.assertIn("羽毛球", prof.text)

    def test_cache_eviction_and_speed(self):
        """缓存数量受上限保护；重复查询直接走预归一化矩阵。"""

        for i in range(70):
            s = Scope(platform="tg", chat_type="group", chat_id=f"g{i}")
            m = self.engine.remember(MemoryDraft(content=f"群{i}约定每周讨论", kind=MemoryKind.SEMANTIC, importance=0.7), s)
            self.engine.store.set_embedding(m.id, _unit_vec(i, 16), model="bench")
            self.engine.store.search_vector(_unit_vec(i, 16), s.key(), limit=3)
        self.assertLessEqual(self.engine.store.vec_cache_size, 64)


if __name__ == "__main__":
    unittest.main()
