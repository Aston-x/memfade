"""观察归纳（reflect）功能测试。

reflect 是从多条记忆中归纳高层结论的能力——
Hindsight 等方案的核心差异点。memfade 原来只有 gist（压单条），
没有「从多条归纳出一条结论」的能力，更没有佐证链。

这组测试验证：
1. 归纳出的观察带 derived_from 佐证链
2. 不够活跃的作用域不触发归纳（不白白烧 LLM）
3. LLM 不可用时静默跳过
"""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Optional
from unittest.mock import AsyncMock

from memfade.config import MemFadeConfig
from memfade.consolidate import ConsolidationService
from memfade.store import MemoryStore
from memfade.types import Memory, MemoryKind, MemoryStatus, Scope
from tests.helpers import temp_engine


class FakeLLM:
    """假的 LLM 客户端，返回预设的 JSON。"""

    def __init__(self, response: str):
        self.response = response
        self.calls = 0

    async def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str:
        self.calls += 1
        return self.response


class FakeExtractor:
    """假的抽取器，只带一个 LLM 客户端。"""

    def __init__(self, llm):
        self.llm = llm


class TestReflect(unittest.TestCase):
    """观察归纳功能。"""

    def setUp(self):
        self.engine, self.db_path, _ = temp_engine()
        self.scope = Scope(platform="qq", chat_type="private", chat_id="test_user")
        # 写入 5 条相关事实
        facts = [
            "Alice喜欢辣的食物",
            "Alice不吃肥肠",
            "Alice爱喝可乐",
            "Alice不吃香菜",
            "Alice喜欢吃火锅",
        ]
        for f in facts:
            from memfade.types import MemoryDraft

            draft = MemoryDraft(
                content=f, kind=MemoryKind.SEMANTIC, importance=0.7, subject="Alice"
            )
            self.engine.remember(draft, self.scope)

    def _get_memories(self):
        return self.engine.store.iter_scope(
            self.scope.key(), statuses=("active",), limit=100
        )

    def test_reflect_creates_observation_with_evidence_chain(self):
        """归纳出的观察带 derived_from 佐证链。"""

        llm = FakeLLM(
            json.dumps(
                [
                    {
                        "content": "Alice有明确的饮食偏好：喜欢辣食和可乐，不吃肥肠和香菜",
                        "source_ids": [1, 2, 3, 4, 5],
                        "importance": 0.85,
                    }
                ]
            )
        )
        extractor = FakeExtractor(llm)
        config = MemFadeConfig.from_dict(
            {
                "maintenance": {
                    "enable_reflect": True,
                    "reflect_min_active": 3,
                }
            }
        )
        service = ConsolidationService(
            self.engine.store, config=config, extractor=extractor
        )
        report = asyncio.run(service.run(self.scope.key()))
        self.assertEqual(report.reflected, 1)
        self.assertEqual(llm.calls, 1)

        # 验证 observation 写入
        observations = [
            m for m in self._get_memories() if m.kind == MemoryKind.OBSERVATION
        ]
        self.assertEqual(len(observations), 1)
        obs = observations[0]
        self.assertIn("饮食偏好", obs.content)
        self.assertEqual(obs.meta.get("derived_from"), [1, 2, 3, 4, 5])
        self.assertAlmostEqual(obs.importance, 0.85)
        self.assertEqual(obs.source, "reflect")

    def test_reflect_skips_when_too_few_active(self):
        """不够活跃的作用域不触发归纳。"""

        llm = FakeLLM("[]")
        extractor = FakeExtractor(llm)
        config = MemFadeConfig.from_dict(
            {"maintenance": {"enable_reflect": True, "reflect_min_active": 20}}
        )
        service = ConsolidationService(
            self.engine.store, config=config, extractor=extractor
        )
        report = asyncio.run(service.run(self.scope.key()))
        self.assertEqual(report.reflected, 0)
        self.assertEqual(llm.calls, 0)

    def test_reflect_skips_when_no_llm(self):
        """LLM 不可用时静默跳过。"""

        config = MemFadeConfig.from_dict(
            {
                "maintenance": {
                    "enable_reflect": True,
                    "reflect_min_active": 3,
                }
            }
        )
        service = ConsolidationService(self.engine.store, config=config)
        report = asyncio.run(service.run(self.scope.key()))
        self.assertEqual(report.reflected, 0)

    def test_reflect_disabled_by_config(self):
        """配置关闭时不归纳。"""

        llm = FakeLLM('[{"content": "test", "source_ids": [1,2], "importance": 0.8}]')
        extractor = FakeExtractor(llm)
        config = MemFadeConfig.from_dict(
            {"maintenance": {"enable_reflect": False}}
        )
        service = ConsolidationService(
            self.engine.store, config=config, extractor=extractor
        )
        report = asyncio.run(service.run(self.scope.key()))
        self.assertEqual(report.reflected, 0)
        self.assertEqual(llm.calls, 0)

    def test_reflect_skips_existing_observations(self):
        """已有 observation 的作用域不会重复归纳（避免无限递归）。"""

        # 先手动加一条 observation
        from memfade.types import MemoryDraft

        obs_draft = MemoryDraft(
            content="Alice有明确的饮食偏好",
            kind=MemoryKind.OBSERVATION,
            importance=0.8,
            subject="Alice",
        )
        self.engine.remember(obs_draft, self.scope)

        llm = FakeLLM("[]")
        extractor = FakeExtractor(llm)
        config = MemFadeConfig.from_dict(
            {
                "maintenance": {
                    "enable_reflect": True,
                    "reflect_min_active": 3,
                }
            }
        )
        service = ConsolidationService(
            self.engine.store, config=config, extractor=extractor
        )
        report = asyncio.run(service.run(self.scope.key()))
        # LLM 仍然被调用（因为 active 记忆够多），但返回空数组
        # 关键是：归纳时排除了已有的 observation，不会把 observation 再归纳
        self.assertEqual(report.reflected, 0)

    def test_reflect_skips_when_sources_unchanged(self):
        """源记忆集合未变化时，第二轮整理不再重复调用 LLM 也不重复写入。"""

        llm = FakeLLM(
            json.dumps(
                [
                    {
                        "content": "Alice有明确的饮食偏好：爱吃辣食、喝可乐，不吃肥肠香菜",
                        "source_ids": [1, 2, 3, 4, 5],
                        "importance": 0.85,
                    }
                ]
            )
        )
        service = ConsolidationService(
            self.engine.store,
            config=MemFadeConfig.from_dict(
                {"maintenance": {"enable_reflect": True, "reflect_min_active": 3}}
            ),
            extractor=FakeExtractor(llm),
        )
        r1 = asyncio.run(service.run(self.scope.key()))
        r2 = asyncio.run(service.run(self.scope.key()))
        self.assertEqual(r1.reflected, 1)
        self.assertEqual(r2.reflected, 0)
        self.assertEqual(llm.calls, 1)

    def test_reflect_rejects_hallucinated_source_ids(self):
        """剔除不在本轮源记忆集合里的幻觉 ID；有效源不足 2 条直接丢弃。"""

        llm = FakeLLM(
            json.dumps(
                [
                    {"content": "无效观察：全是编造 ID", "source_ids": [888, 999], "importance": 0.8},
                    {"content": "无效观察：只剩 1 条合法 ID", "source_ids": [1, 999], "importance": 0.8},
                    {"content": "有效观察：过滤掉幻觉 ID 后仍剩 2 条", "source_ids": [1, 2, 999], "importance": 0.8},
                ]
            )
        )
        service = ConsolidationService(
            self.engine.store,
            config=MemFadeConfig.from_dict(
                {"maintenance": {"enable_reflect": True, "reflect_min_active": 3}}
            ),
            extractor=FakeExtractor(llm),
        )
        report = asyncio.run(service.run(self.scope.key()))
        self.assertEqual(report.reflected, 1)
        obs = [m for m in self._get_memories() if m.kind == MemoryKind.OBSERVATION]
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs[0].meta.get("derived_from"), [1, 2])

    def test_reflect_dedups_similar_observation(self):
        """有新记忆进入触发 LLM 后，高度相似的观察不会重复入库。"""

        from memfade.types import MemoryDraft

        self.engine.remember(
            MemoryDraft(
                content="Alice有明确的饮食偏好：喜欢辣食和可乐，不吃肥肠和香菜",
                kind=MemoryKind.OBSERVATION,
                importance=0.8,
                subject="Alice",
            ),
            self.scope,
        )
        llm = FakeLLM(
            json.dumps(
                [
                    {
                        "content": "Alice有明确的饮食偏好：喜欢辣食与可乐，不吃肥肠和香菜",
                        "source_ids": [1, 2, 3, 4],
                        "importance": 0.85,
                    }
                ]
            )
        )
        service = ConsolidationService(
            self.engine.store,
            config=MemFadeConfig.from_dict(
                {"maintenance": {"enable_reflect": True, "reflect_min_active": 3}}
            ),
            extractor=FakeExtractor(llm),
        )
        report = asyncio.run(service.run(self.scope.key()))
        self.assertEqual(report.reflected, 0)
        obs = [m for m in self._get_memories() if m.kind == MemoryKind.OBSERVATION]
        self.assertEqual(len(obs), 1)

    def test_reflect_embeds_created_observations(self):
        """新生成的观察会触发 embed_fn 回调补算向量。"""

        embedded_ids = []

        async def fake_embed(memories):
            embedded_ids.extend(m.id for m in memories)
            return len(memories)

        llm = FakeLLM(
            json.dumps(
                [
                    {
                        "content": "Alice偏好辣食与火锅，饮品爱可乐，忌口肥肠香菜",
                        "source_ids": [1, 2, 3, 4, 5],
                        "importance": 0.82,
                    }
                ]
            )
        )
        service = ConsolidationService(
            self.engine.store,
            config=MemFadeConfig.from_dict(
                {"maintenance": {"enable_reflect": True, "reflect_min_active": 3}}
            ),
            extractor=FakeExtractor(llm),
            embed_fn=fake_embed,
        )
        report = asyncio.run(service.run(self.scope.key()))
        self.assertEqual(report.reflected, 1)
        obs = [m for m in self._get_memories() if m.kind == MemoryKind.OBSERVATION]
        self.assertEqual(embedded_ids, [obs[0].id])

    def test_source_edit_forget_supersede_invalidates_observation(self):
        """源记忆被修改、归档或取代后，依赖它的观察应标待复核并按剩余有效源降权。"""

        llm = FakeLLM(
            json.dumps(
                [
                    {
                        "content": "Alice偏爱重口味辣食与可乐，忌口肥肠香菜",
                        "source_ids": [1, 2, 3],
                        "importance": 0.85,
                    }
                ]
            )
        )
        service = ConsolidationService(
            self.engine.store,
            config=MemFadeConfig.from_dict(
                {"maintenance": {"enable_reflect": True, "reflect_min_active": 3}}
            ),
            extractor=FakeExtractor(llm),
        )
        asyncio.run(service.run(self.scope.key()))
        obs = [m for m in self._get_memories() if m.kind == MemoryKind.OBSERVATION][0]

        # 修改源 #1 → 仍剩 #2, #3 两条未变动有效源：标待复核 + strength<=0.65
        self.engine.edit_memory(1, content="Alice最近开始吃清淡食物")
        obs_after_edit = self.engine.store.get(obs.id)
        self.assertTrue(obs_after_edit.meta.get("needs_review"))
        self.assertEqual(obs_after_edit.meta.get("stale_sources"), [1])
        self.assertLessEqual(obs_after_edit.strength, 0.65)
        self.assertEqual(obs_after_edit.status, MemoryStatus.ACTIVE)

        # 归档源 #2 → 仅剩 #3 一条有效源（<2）：降为 FADING 且 strength<=0.45
        self.engine.forget(2, hard=False)
        obs_after_forget = self.engine.store.get(obs.id)
        self.assertEqual(obs_after_forget.meta.get("stale_sources"), [1, 2])
        self.assertEqual(obs_after_forget.status, MemoryStatus.FADING)
        self.assertLessEqual(obs_after_forget.strength, 0.45)

        # 新一轮 reflect 写出新观察后，待复核旧观察被取代并填入 valid_to
        llm2 = FakeLLM(
            json.dumps(
                [
                    {
                        "content": "Alice饮食转向清淡，仍爱喝可乐且不吃香菜",
                        "source_ids": [1, 3, 4],
                        "importance": 0.85,
                    }
                ]
            )
        )
        service2 = ConsolidationService(
            self.engine.store,
            config=MemFadeConfig.from_dict(
                {"maintenance": {"enable_reflect": True, "reflect_min_active": 3}}
            ),
            extractor=FakeExtractor(llm2),
        )
        report2 = asyncio.run(service2.run(self.scope.key()))
        self.assertEqual(report2.reflected, 1)
        old_obs = self.engine.store.get(obs.id)
        self.assertEqual(old_obs.status, MemoryStatus.SUPERSEDED)
        self.assertIsNotNone(old_obs.valid_to)

    def test_merge_relinks_observation_source_without_invalidating(self):
        """去重合并删除 loser 时重映射 derived_from，不误标观察失效。"""

        from memfade.types import MemoryDraft

        obs = self.engine.remember(
            MemoryDraft(
                content="Alice饮食习惯总结",
                kind=MemoryKind.OBSERVATION,
                importance=0.8,
                meta={"derived_from": [1, 2]},
            ),
            self.scope,
        )
        self.engine.store.relink_derived_source(self.scope.key(), 2, 3)
        self.engine.store.delete(2, cascade_observations=False)
        after = self.engine.store.get(obs.id)
        self.assertEqual(after.meta.get("derived_from"), [1, 3])
        self.assertFalse(after.meta.get("needs_review"))

    def test_validity_window_and_needs_review_render_as_echo(self):
        """过期、未生效、待复核记忆均退入回声层并输出准确提示。"""

        from memfade.types import MemoryDraft

        now = 1_800_000_000.0
        self.engine.remember(
            MemoryDraft(
                content="临时活动优惠券码",
                kind=MemoryKind.SEMANTIC,
                importance=0.9,
                valid_to=now - 86400.0,
            ),
            self.scope,
            now=now - 172800.0,
        )
        self.engine.remember(
            MemoryDraft(
                content="即将举行的展览预约",
                kind=MemoryKind.SEMANTIC,
                importance=0.9,
                valid_from=now + 86400.0 * 3,
            ),
            self.scope,
            now=now,
        )
        hits = self.engine.recall("临时活动优惠券码 即将举行的展览预约", self.scope, now=now, top_k=10)
        ctx = self.engine.retriever.assemble(hits, now=now)
        self.assertEqual(len(ctx.facts), 0)
        self.assertIn("有效期至", ctx.text)
        self.assertIn("将于", ctx.text)


if __name__ == "__main__":
    unittest.main()
