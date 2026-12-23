"""离线整理测试。"""

from __future__ import annotations

import os
import time
import unittest

from memfade.types import MemoryDraft, MemoryKind, MemoryStatus, Scope
from tests.helpers import temp_engine


SCOPE = Scope(platform="qq", chat_type="group", chat_id="1")
DAY = 86400.0


class TestPolarityConflict(unittest.TestCase):
    """否定翻转的判定（内容层的兜底）。

    三元组靠模型自觉，「喜欢吃辣」和「现在不吃辣」很可能填不出一样的
    subject/predicate，所以还得有一层内容判定。
    """

    def test_positive_and_negative_versions_conflict(self):
        from memfade.store import _polarity_conflict

        for a, b in (
            ("喜欢吃辣", "现在不吃辣"),
            ("BotName喜欢吃辣的食物", "BotName现在不吃辣的食物"),
            ("喜欢吃辣的食物", "现在不吃辣的食物了"),
        ):
            self.assertTrue(_polarity_conflict(a, b), "%s vs %s 该判矛盾" % (a, b))
            self.assertTrue(_polarity_conflict(b, a), "顺序不该影响判定")

    def test_different_objects_do_not_conflict(self):
        from memfade.store import _polarity_conflict

        for a, b in (
            ("不喜欢辣", "喜欢麻辣烫"),
            ("喜欢辣", "喜欢麻辣烫"),
            ("喜欢猫", "喜欢狗"),
            ("住在杭州", "住在上海"),
        ):
            self.assertFalse(_polarity_conflict(a, b), "%s vs %s 不该判矛盾" % (a, b))

class TestConsolidation(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine, self.path, self.config = temp_engine()

    def tearDown(self):
        self.engine.close()
        for suffix in ("", "-wal", "-shm"):
            path = self.path + suffix
            if os.path.exists(path):
                os.remove(path)

    def _age(self, mem, days):
        old = time.time() - days * DAY
        mem.anchor_at = old
        mem.created_at = old
        mem.updated_at = old
        self.engine.store.update(mem)
        return mem

    async def test_decay_pass_moves_old_events_down(self):
        draft = MemoryDraft(content="很久以前的一次事件", kind=MemoryKind.EPISODIC, importance=0.4)
        mem = self.engine.remember(draft, SCOPE)
        self._age(mem, 30)
        await self.engine.consolidate(SCOPE)
        after = self.engine.store.get(mem.id)
        self.assertNotEqual(after.status, MemoryStatus.ACTIVE)

    async def test_consolidation_is_idempotent(self):
        draft = MemoryDraft(content="幂等性测试事件", kind=MemoryKind.EPISODIC, importance=0.4)
        mem = self.engine.remember(draft, SCOPE)
        self._age(mem, 20)
        await self.engine.consolidate(SCOPE)
        first = self.engine.store.get(mem.id)
        await self.engine.consolidate(SCOPE)
        await self.engine.consolidate(SCOPE)
        second = self.engine.store.get(mem.id)
        self.assertEqual(first.status, second.status, "重复整理不应改变档位")
        self.assertEqual(first.strength, second.strength, "重复整理不应改变强度")

    async def test_gist_is_generated(self):
        draft = MemoryDraft(
            content="上周三和BotName一起去吃了炸鸡还喝了奶茶",
            kind=MemoryKind.EPISODIC,
            importance=0.4,
        )
        mem = self.engine.remember(draft, SCOPE)
        self._age(mem, 25)
        await self.engine.consolidate(SCOPE)
        after = self.engine.store.get(mem.id)
        if after.status is MemoryStatus.GISTED:
            self.assertTrue(after.summary, "淡化成 gist 档应生成摘要")
            self.assertLessEqual(len(after.summary), self.config.fade.gist_max_chars + 5)

    async def test_merge_near_duplicates(self):
        a = self.engine.remember(
            MemoryDraft(content="二十块加价仲裁还没解决", kind=MemoryKind.EPISODIC, importance=0.6),
            SCOPE,
            skip_dedup=True,
        )
        b = self.engine.remember(
            MemoryDraft(content="二十块加价仲裁还没解决呢", kind=MemoryKind.EPISODIC, importance=0.6),
            SCOPE,
            skip_dedup=True,
        )
        report = await self.engine.consolidate(SCOPE)
        self.assertGreaterEqual(report.merged, 1, "近似重复应被合并")
        remaining = [self.engine.store.get(a.id), self.engine.store.get(b.id)]
        alive = [r for r in remaining if r is not None]
        self.assertEqual(len(alive), 1, "合并后只应剩一条")

    async def test_merge_keeps_evidence(self):
        a = self.engine.remember(
            MemoryDraft(content="二十块加价仲裁还没解决", kind=MemoryKind.EPISODIC, importance=0.6),
            SCOPE,
            skip_dedup=True,
        )
        b = self.engine.remember(
            MemoryDraft(content="二十块加价仲裁还没解决呢", kind=MemoryKind.EPISODIC, importance=0.6),
            SCOPE,
            skip_dedup=True,
        )
        await self.engine.consolidate(SCOPE)
        survivor = self.engine.store.get(a.id) or self.engine.store.get(b.id)
        self.assertIsNotNone(survivor)
        self.assertTrue(survivor.meta.get("merged_from"), "被合并方的原文要留档")

    async def test_supersede_conflicting_facts(self):
        old = self.engine.remember(
            MemoryDraft(
                content="BotName住在北京",
                kind=MemoryKind.SEMANTIC,
                importance=0.85,
                subject="BotName",
                predicate="住在",
                object="北京",
            ),
            SCOPE,
        )
        new = self.engine.remember(
            MemoryDraft(
                content="BotName住在上海",
                kind=MemoryKind.SEMANTIC,
                importance=0.85,
                subject="BotName",
                predicate="住在",
                object="上海",
            ),
            SCOPE,
        )
        report = await self.engine.consolidate(SCOPE)
        self.assertGreaterEqual(report.superseded, 1)
        self.assertEqual(self.engine.store.get(old.id).status, MemoryStatus.SUPERSEDED)
        self.assertIsNotNone(self.engine.store.get(new.id))

    async def test_pinned_never_decays(self):
        draft = MemoryDraft(content="置顶的记忆", kind=MemoryKind.SEMANTIC, importance=0.8)
        mem = self.engine.remember(draft, SCOPE)
        self.engine.pin(mem.id)
        self._age(self.engine.store.get(mem.id), 400)
        await self.engine.consolidate(SCOPE)
        after = self.engine.store.get(mem.id)
        self.assertEqual(after.status, MemoryStatus.ACTIVE)
        self.assertTrue(after.pinned)

    async def test_report_shape(self):
        report = await self.engine.consolidate(SCOPE)
        data = report.as_dict()
        for key in ("scanned", "decayed", "status_changed", "gisted", "merged", "superseded", "purged"):
            self.assertIn(key, data)

    async def test_trim_over_cap(self):
        self.config.maintenance.max_memories_per_scope = 5
        samples = [
            "今天中午在楼下吃了炸鸡",
            "晚上加班到很晚才回家",
            "周末打算去爬山看日出",
            "最近在追一部科幻剧",
            "养的那盆绿萝终于开花了",
            "换了新的机械键盘手感不错",
            "感冒了嗓子有点疼",
            "地铁上遇到一个很 funny 的小孩",
            "论文被导师打回来重写",
            "存款终于够买那台显示器",
            "学着做了一锅红烧肉",
            "信用卡账单又超预算了",
        ]
        for text in samples:
            draft = MemoryDraft(content=text, kind=MemoryKind.EPISODIC, importance=0.4)
            self.engine.remember(draft, SCOPE)
        self.assertEqual(self.engine.store.count(SCOPE.key()), 12)
        await self.engine.consolidate(SCOPE)
        after = self.engine.store.count(SCOPE.key())
        self.assertLessEqual(after, 5, "超出上限后应当淘汰最弱的")

    async def test_trim_keeps_pinned(self):
        self.config.maintenance.max_memories_per_scope = 3
        keep = self.engine.remember(
            MemoryDraft(content="置顶不许动的重要事实", kind=MemoryKind.SEMANTIC, importance=0.95), SCOPE
        )
        self.engine.pin(keep.id)
        samples = [
            "去超市补货了日用品",
            "骑车上班的路上被淋湿了",
            "整理柜子翻出来一张旧照片",
            "预约了下周的体检",
            "试做了新的咖啡冲泡方式",
            "朋友寄了一箱东北的苹果",
            "把旧手机里的照片备份了",
            "计划暑期去一趟青海湖",
            "拼好了一个很久以前买的模型",
            "在读书会分享了一本书",
        ]
        for text in samples:
            draft = MemoryDraft(content=text, kind=MemoryKind.EPISODIC, importance=0.3)
            self.engine.remember(draft, SCOPE)
        await self.engine.consolidate(SCOPE)
        self.assertIsNotNone(self.engine.store.get(keep.id), "置顶的记忆不该被淘汰")

    async def test_conflict_detected_without_subject(self):
        """模型没填 subject/predicate 时，也要能发现「同一件事的两个版本」。"""

        old = self.engine.remember(
            MemoryDraft(content="BotName住在杭州", kind=MemoryKind.SEMANTIC, importance=0.85), SCOPE
        )
        new = self.engine.remember(
            MemoryDraft(content="BotName住在上海", kind=MemoryKind.SEMANTIC, importance=0.85), SCOPE
        )
        self.assertIsNotNone(old)
        self.assertIsNotNone(new)
        report = await self.engine.consolidate(SCOPE)
        self.assertGreaterEqual(report.superseded, 1, "旧值该被取代")

    async def test_different_topics_are_not_conflicts(self):
        a = self.engine.remember(
            MemoryDraft(content="Alice在做小红书账号", kind=MemoryKind.SEMANTIC, importance=0.8), SCOPE
        )
        b = self.engine.remember(
            MemoryDraft(content="Alice在备赛ProgrammingContest", kind=MemoryKind.SEMANTIC, importance=0.8), SCOPE
        )
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        report = await self.engine.consolidate(SCOPE)
        self.assertEqual(report.superseded, 0, "不同的事不该被判成矛盾")

    async def test_preference_change_supersedes_old(self):
        """偏好变了（「喜欢吃辣」→「现在不吃辣」）旧事实要让位。

        这两条的 subject/predicate 未必填得一致（三元组靠模型自觉），
        所以还有一层内容兜底：去掉否定词后高度相似 + 否定状态相反。
        """

        old = self.engine.remember(
            MemoryDraft(content="BotName喜欢吃辣的食物", kind=MemoryKind.PREFERENCE, importance=0.8),
            SCOPE,
        )
        new = self.engine.remember(
            MemoryDraft(content="BotName现在不吃辣的食物了", kind=MemoryKind.PREFERENCE, importance=0.8),
            SCOPE,
        )
        self.assertIsNotNone(old)
        self.assertIsNotNone(new)
        report = await self.engine.consolidate(SCOPE)
        self.assertGreaterEqual(report.superseded, 1, "旧偏好该退场")

    async def test_short_preference_change_supersedes_old(self):
        """短句版的偏好变化也要抓到。

        「喜欢吃辣」vs「吃辣」（去掉否定后）——Dice 只有 0.5，
        够不着 0.68 的门槛。靠「短的是长的后缀且只差几个字」补上。
        """

        old = self.engine.remember(
            MemoryDraft(content="喜欢吃辣", kind=MemoryKind.PREFERENCE, importance=0.8), SCOPE
        )
        new = self.engine.remember(
            MemoryDraft(content="现在不吃辣", kind=MemoryKind.PREFERENCE, importance=0.8), SCOPE
        )
        self.assertIsNotNone(old)
        self.assertIsNotNone(new)
        report = await self.engine.consolidate(SCOPE)
        self.assertGreaterEqual(report.superseded, 1, "短句版的偏好变化也该抓到")

    async def test_compatible_preferences_are_not_conflicts(self):
        """「不喜欢辣」与「喜欢麻辣烫」并不矛盾，别误判。"""

        a = self.engine.remember(
            MemoryDraft(content="BotName不喜欢辣", kind=MemoryKind.PREFERENCE, importance=0.8), SCOPE
        )
        b = self.engine.remember(
            MemoryDraft(content="BotName喜欢麻辣烫", kind=MemoryKind.PREFERENCE, importance=0.8), SCOPE
        )
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        report = await self.engine.consolidate(SCOPE)
        self.assertEqual(report.superseded, 0, "两条偏好并不矛盾")

    async def test_status_change_counter_works(self):
        """「有多少条换了档位」这个计数必须是准的。

        之前 `updated = mem` 是同一个对象，改完 status 再比较必然相等，
        计数恒为 0——看起来一切正常，实际什么变化都看不出来。
        """

        mem = self.engine.remember(
            MemoryDraft(content="BotName喜欢辣的东西", kind=MemoryKind.SEMANTIC, importance=0.65), SCOPE
        )
        self.assertIsNotNone(mem)
        old = time.time() - 200 * 86400.0
        mem.anchor_at = old
        mem.created_at = old
        self.engine.store.update(mem)
        report = await self.engine.consolidate(SCOPE)
        self.assertGreaterEqual(report.status_changed, 1, "换档的条数应该被统计到")
        self.assertEqual(self.engine.store.get(mem.id).status, MemoryStatus.FADING)

    async def test_multivalue_preferences_not_superseded(self):
        """多值偏好（结构化与无结构化）绝不能互相误杀。"""

        m1 = self.engine.remember(
            MemoryDraft(
                content="Alice喜欢辣的食物",
                kind=MemoryKind.PREFERENCE,
                importance=0.8,
                subject="Alice",
                predicate="喜欢",
                object="辣的食物",
            ),
            SCOPE,
        )
        m2 = self.engine.remember(
            MemoryDraft(
                content="Alice喜欢吃火锅",
                kind=MemoryKind.PREFERENCE,
                importance=0.8,
                subject="Alice",
                predicate="喜欢",
                object="火锅",
            ),
            SCOPE,
        )
        m3 = self.engine.remember(
            MemoryDraft(content="Alice不吃肥肠", kind=MemoryKind.PREFERENCE, importance=0.8),
            SCOPE,
        )
        m4 = self.engine.remember(
            MemoryDraft(content="Alice不吃香菜", kind=MemoryKind.PREFERENCE, importance=0.8),
            SCOPE,
        )
        report = await self.engine.consolidate(SCOPE)
        self.assertEqual(report.superseded, 0, "多值偏好不该互判矛盾")
        for m in (m1, m2, m3, m4):
            self.assertEqual(self.engine.store.get(m.id).status, MemoryStatus.ACTIVE)

    async def test_structured_polarity_flip_supersedes(self):
        """同主语、同宾语但结构化谓语极性互反（「喜欢」vs「不喜欢」）应正确取代。"""

        old = self.engine.remember(
            MemoryDraft(
                content="Alice喜欢香菜",
                kind=MemoryKind.PREFERENCE,
                importance=0.8,
                subject="Alice",
                predicate="喜欢",
                object="香菜",
            ),
            SCOPE,
        )
        new = self.engine.remember(
            MemoryDraft(
                content="Alice不喜欢香菜",
                kind=MemoryKind.PREFERENCE,
                importance=0.8,
                subject="Alice",
                predicate="不喜欢",
                object="香菜",
            ),
            SCOPE,
        )
        report = await self.engine.consolidate(SCOPE)
        self.assertEqual(report.superseded, 1)
        self.assertEqual(self.engine.store.get(old.id).status, MemoryStatus.SUPERSEDED)
        self.assertEqual(self.engine.store.get(new.id).status, MemoryStatus.ACTIVE)

    async def test_single_value_shared_object_prefix_conflicts(self):
        """单值谓语带相同短宾语前缀（「北京朝阳区」vs「北京海淀区」）仍能检出矛盾。"""

        old = self.engine.remember(
            MemoryDraft(content="BotName住在北京朝阳区", kind=MemoryKind.SEMANTIC, importance=0.85),
            SCOPE,
        )
        new = self.engine.remember(
            MemoryDraft(content="BotName住在北京海淀区", kind=MemoryKind.SEMANTIC, importance=0.85),
            SCOPE,
        )
        report = await self.engine.consolidate(SCOPE)
        self.assertEqual(report.superseded, 1)
        self.assertEqual(self.engine.store.get(old.id).status, MemoryStatus.SUPERSEDED)
        self.assertEqual(self.engine.store.get(new.id).status, MemoryStatus.ACTIVE)

    async def test_one_sided_structured_still_catches_conflict(self):
        """只有一边填了三元组时，兜底分支仍要捕获真正的单值矛盾。"""

        old = self.engine.remember(
            MemoryDraft(
                content="BotName住在杭州",
                kind=MemoryKind.SEMANTIC,
                importance=0.85,
                subject="BotName",
                predicate="住在",
                object="杭州",
            ),
            SCOPE,
        )
        new = self.engine.remember(
            MemoryDraft(content="BotName住在上海", kind=MemoryKind.SEMANTIC, importance=0.85),
            SCOPE,
        )
        report = await self.engine.consolidate(SCOPE)
        self.assertEqual(report.superseded, 1)
        self.assertEqual(self.engine.store.get(old.id).status, MemoryStatus.SUPERSEDED)
        self.assertEqual(self.engine.store.get(new.id).status, MemoryStatus.ACTIVE)

    async def test_pinned_and_observation_and_episodic_not_superseded(self):
        """置顶记忆、观察结论和事件类记忆绝不被冲突仲裁取代。"""

        pinned = self.engine.remember(
            MemoryDraft(
                content="BotName住在北京",
                kind=MemoryKind.SEMANTIC,
                importance=0.9,
                subject="BotName",
                predicate="住在",
                object="北京",
            ),
            SCOPE,
        )
        self.engine.pin(pinned.id)
        self.engine.remember(
            MemoryDraft(
                content="BotName住在上海",
                kind=MemoryKind.SEMANTIC,
                importance=0.9,
                subject="BotName",
                predicate="住在",
                object="上海",
            ),
            SCOPE,
        )
        manual_pref = self.engine.remember(
            MemoryDraft(
                content="Alice喜欢抹茶",
                kind=MemoryKind.PREFERENCE,
                importance=0.9,
                subject="Alice",
                predicate="喜欢",
                object="抹茶",
            ),
            SCOPE,
        )
        self.engine.pin(manual_pref.id)
        self.engine.remember(
            MemoryDraft(
                content="Alice不喜欢抹茶",
                kind=MemoryKind.PREFERENCE,
                importance=0.9,
                subject="Alice",
                predicate="不喜欢",
                object="抹茶",
            ),
            SCOPE,
        )
        obs1 = self.engine.remember(
            MemoryDraft(content="BotName住在深圳", kind=MemoryKind.OBSERVATION, importance=0.85),
            SCOPE,
        )
        ep1 = self.engine.remember(
            MemoryDraft(
                content="Alice吃了拉面",
                kind=MemoryKind.EPISODIC,
                importance=0.5,
                subject="Alice",
                predicate="住在",
                object="拉面",
            ),
            SCOPE,
        )
        ep2 = self.engine.remember(
            MemoryDraft(
                content="Alice吃了火锅",
                kind=MemoryKind.EPISODIC,
                importance=0.5,
                subject="Alice",
                predicate="住在",
                object="火锅",
            ),
            SCOPE,
        )
        report = await self.engine.consolidate(SCOPE)
        self.assertEqual(report.superseded, 0)
        self.assertEqual(self.engine.store.get(pinned.id).status, MemoryStatus.ACTIVE)
        self.assertEqual(self.engine.store.get(manual_pref.id).status, MemoryStatus.ACTIVE)
        self.assertEqual(self.engine.store.get(obs1.id).status, MemoryStatus.ACTIVE)
        self.assertEqual(self.engine.store.get(ep1.id).status, MemoryStatus.ACTIVE)
        self.assertEqual(self.engine.store.get(ep2.id).status, MemoryStatus.ACTIVE)

    def test_false_negations_and_time_anchors_and_subjects_safe(self):
        """「特别/非洲/无线/未来」、不同时间锚点、不同主语均不误判极性冲突。"""

        from memfade.dedup import is_near_duplicate
        from memfade.store import _polarity_conflict
        from memfade.types import Memory

        for a, b in (
            ("Alice特别喜欢猫", "Alice喜欢猫"),
            ("Alice喜欢非洲音乐", "Alice喜欢亚洲音乐"),
            ("Alice买了无线耳机", "Alice买了有线耳机"),
            ("今天没下雨", "明天会下雨"),
            ("吃辣", "小明不吃辣"),
        ):
            self.assertFalse(_polarity_conflict(a, b), "%s vs %s 不该误判极性冲突" % (a, b))

        def _mem(mid: int, text: str) -> Memory:
            return Memory(
                id=mid,
                scope_key=SCOPE.key(),
                kind=MemoryKind.SEMANTIC,
                content=text,
                importance=0.8,
                strength=1.0,
                anchor_at=time.time(),
                status=MemoryStatus.ACTIVE,
            )

        self.assertFalse(
            is_near_duplicate(_mem(1, "用户目前住在北京海淀区从事研发工作"), _mem(2, "用户目前不住在北京海淀区从事研发工作"), 0.8),
            "极性相反的长句绝不该判为重复",
        )
        self.assertFalse(
            is_near_duplicate(_mem(1, "Alice银行卡余额目前还有300元"), _mem(2, "Alice银行卡余额目前还有500元"), 0.8),
            "核心数字不同的长句绝不该判为重复",
        )
