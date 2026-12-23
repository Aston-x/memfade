"""SQLite 存储层。

单文件、零外部服务。所有检索路径共用同一条作用域过滤：

    scope_key = 当前会话  OR  cross_scope = 1

注意这里**没有**「找不到就退回全局」的兜底。宁可这条消息没有记忆可用，
也不能把别的会话的内容漏进来——这正是很多聊天机器人记忆越用越乱的
真实成因（同一套记忆在私聊里沉淀，跑到群里被读出来）。
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import struct
import threading
import time
from typing import Any, Dict, Iterable, Optional, Sequence

from .types import Memory, MemoryKind, MemoryStatus

_LOG = logging.getLogger("memfade.store")

try:  # numpy 可选：装了走矩阵运算，没装走纯 Python
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_key     TEXT    NOT NULL,
    kind          TEXT    NOT NULL,
    content       TEXT    NOT NULL,
    summary       TEXT    NOT NULL DEFAULT '',
    importance    REAL    NOT NULL DEFAULT 0.5,
    strength      REAL    NOT NULL DEFAULT 1.0,
    anchor_at     REAL    NOT NULL,
    status        TEXT    NOT NULL DEFAULT 'active',
    created_at    REAL    NOT NULL,
    updated_at    REAL    NOT NULL,
    last_recalled_at REAL,
    recall_count  INTEGER NOT NULL DEFAULT 0,
    pinned        INTEGER NOT NULL DEFAULT 0,
    cross_scope   INTEGER NOT NULL DEFAULT 0,
    subject       TEXT    NOT NULL DEFAULT '',
    predicate     TEXT    NOT NULL DEFAULT '',
    object        TEXT    NOT NULL DEFAULT '',
    source        TEXT    NOT NULL DEFAULT '',
    superseded_by INTEGER,
    valid_from    REAL,
    valid_to      REAL,
    content_hash  TEXT    NOT NULL DEFAULT '',
    fts_tokens    TEXT    NOT NULL DEFAULT '',
    meta          TEXT    NOT NULL DEFAULT '{}',
    embedding     BLOB
);

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_mem_scope_status ON memories(scope_key, status);
CREATE INDEX IF NOT EXISTS idx_mem_hash         ON memories(content_hash);
CREATE INDEX IF NOT EXISTS idx_mem_created       ON memories(created_at);
CREATE INDEX IF NOT EXISTS idx_mem_kind          ON memories(kind);
CREATE INDEX IF NOT EXISTS idx_mem_subject       ON memories(subject, predicate);
CREATE INDEX IF NOT EXISTS idx_mem_cross         ON memories(cross_scope, status);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    tokens,
    mem_id UNINDEXED,
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(mem_id, tokens) VALUES (new.id, new.fts_tokens);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    DELETE FROM memories_fts WHERE mem_id = old.id;
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    DELETE FROM memories_fts WHERE mem_id = old.id;
    INSERT INTO memories_fts(mem_id, tokens) VALUES (new.id, new.fts_tokens);
END;
"""

# 存储层 schema 版本。升级时靠它决定要不要跑迁移。
#
# 为什么需要：插件是**装到别人机器上**的——
# 老版本建出来的库必须能直接被新版本打开，
# 不能因为多了一列就 INSERT 报错、插件起不来。
SCHEMA_VERSION = 3


def _declared_columns() -> Dict[str, str]:
    """从建表语句里解析出「列名 → 类型」，供迁移比对。"""

    import re

    body = _SCHEMA.split("CREATE TABLE IF NOT EXISTS memories (", 1)[-1]
    body = body.split(")", 1)[0]
    columns: Dict[str, str] = {}
    for line in body.splitlines():
        line = line.strip().rstrip(",")
        if not line or line.startswith("--"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0]
        if name.upper() in ("PRIMARY", "UNIQUE", "FOREIGN", "CHECK"):
            continue
        columns[name] = parts[1].upper()
    return columns


def _row_to_memory(row: sqlite3.Row) -> Memory:
    """数据行 → Memory 对象。"""

    try:
        meta = json.loads(row["meta"] or "{}")
    except (json.JSONDecodeError, TypeError):
        meta = {}
    return Memory(
        id=int(row["id"]),
        scope_key=row["scope_key"],
        kind=MemoryKind(row["kind"]),
        content=row["content"],
        summary=row["summary"] or "",
        importance=float(row["importance"]),
        strength=float(row["strength"]),
        anchor_at=float(row["anchor_at"]),
        status=MemoryStatus(row["status"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        last_recalled_at=row["last_recalled_at"],
        recall_count=int(row["recall_count"]),
        pinned=bool(row["pinned"]),
        cross_scope=bool(row["cross_scope"]),
        subject=row["subject"] or "",
        predicate=row["predicate"] or "",
        object=row["object"] or "",
        source=row["source"] or "",
        superseded_by=row["superseded_by"],
        valid_from=row["valid_from"] if "valid_from" in row.keys() else None,
        valid_to=row["valid_to"] if "valid_to" in row.keys() else None,
        meta=meta if isinstance(meta, dict) else {},
        embedding=row["embedding"],
    )


def pack_vector(vector: Sequence[float]) -> bytes:
    """float32 打包成 BLOB。"""

    return struct.pack(f"<{len(vector)}f", *[float(v) for v in vector])


def unpack_vector(blob: Optional[bytes]) -> Optional[list[float]]:
    """BLOB → float 列表。"""

    if not blob:
        return None
    count = len(blob) // 4
    if count == 0:
        return None
    return list(struct.unpack(f"<{count}f", blob[: count * 4]))


def _normalize_pairs(raw: list[tuple[float, int]]) -> list[tuple[int, float]]:
    """把一组 (原始分, id) 归一化到 [0,1]，保持顺序。

    ⚠ 这里用的是**按最大值归一化**，不是 min-max。

    min-max 在候选很少时会制造断崖：两条候选里分数低的那条直接变成 0，
    于是「短而无关的文档」会因为 BM25 稍高就把「长而重要的文档」压下去——
    相关度差距能轻易盖过显著性的差距。

    按最大值归一化保留**比例**：最好的拿 1.0，其余按比例拿分，谁都不会凭空归零。
    """

    if not raw:
        return []
    hi = max(s for s, _ in raw)
    out: list[tuple[int, float]] = []
    for score, mid in raw:
        normalized = 1.0 if hi <= 0 else max(0.0, score) / hi
        out.append((mid, normalized))
    return out


def _median(values: Sequence[float]) -> float:
    """中位数（不依赖 numpy）。"""

    items = sorted(float(v) for v in values)
    if not items:
        return 0.0
    mid = len(items) // 2
    if len(items) % 2:
        return items[mid]
    return (items[mid - 1] + items[mid]) / 2.0


# 单值互斥谓语：同一主语在当前时刻通常只有一个取值。
# 多值累加谓语（喜欢/爱喝/不吃/讨厌/怕/玩/养/有/会/是 等）绝不列入此表，
# 避免「喜欢辣」与「喜欢火锅」、「不吃肥肠」与「不吃香菜」互相取代。
_SINGLE_VALUE_PREDICATES: frozenset[str] = frozenset(
    {
        "住在", "居住在", "居住地", "现居", "现住在", "定居", "定居在",
        "搬到", "搬到了", "位于", "所在城市", "所在地", "所在学校", "所在公司", "所在部门",
        "职业", "工作是", "职位", "职务", "头衔", "身份",
        "就读", "就读于", "学校", "大学", "毕业于", "学历", "年级", "班级", "专业",
        "年龄", "岁数", "生日", "出生日期", "出生年份", "出生于", "出生在",
        "出生地", "家乡", "籍贯", "老家", "老家在",
        "性别", "血型", "身高", "体重", "星座", "mbti",
        "手机号", "手机号码", "电话", "电话号码", "邮箱", "电子邮箱",
        "微信号", "qq号", "住址", "地址",
        "姓名", "真名", "名字", "昵称", "网名", "叫",
        "婚姻状态", "感情状态", "宠物名", "宠物名字",
        "lives_in", "lives in", "resides_in", "location", "city",
        "job", "occupation", "age", "birthday", "birth_date",
        "hometown", "gender", "blood_type", "height", "weight",
        "phone", "email", "school", "university", "major",
        "name", "nickname",
    }
)
# 用于兜底前缀匹配的单值谓语表达（按长度降序，优先匹配更具体的短语）
_SINGLE_VALUE_TAIL_PREFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            "住在", "居住在", "现居", "现住在", "定居在", "定居于", "搬到了", "搬到",
            "位于", "居住地是", "居住地为", "所在地是", "所在城市是", "所在学校是",
            "所在公司是", "所在部门是",
            "职业是", "职业为", "工作是", "职位是", "职务是", "头衔是", "身份是",
            "就读于", "毕业于", "学校是", "大学是", "学历是", "年级是", "班级是", "专业是",
            "年龄是", "岁数是", "生日是", "出生日期是", "出生年份是", "出生于", "出生在",
            "出生地是", "家乡是", "籍贯是", "老家在", "老家是",
            "性别是", "血型是", "身高是", "体重是", "星座是", "mbti是",
            "手机号是", "手机号码是", "电话是", "电话号码是", "邮箱是", "电子邮箱是",
            "微信号是", "qq号是", "住址是", "地址是",
            "姓名是", "真名是", "名字是", "昵称是", "网名是",
            "婚姻状态是", "感情状态是", "宠物名是", "宠物名字是",
        },
        key=len,
        reverse=True,
    )
)
# 兜底短宾语共同前缀里禁止出现的动词/连词/标点，防止跨从句误杀
_CLAUSE_BREAK_TOKENS: tuple[str, ...] = (
    ",", "，", ";", "；", "。", "、", "而且", "并且", "但是", "但", "不过",
    "喜欢", "爱吃", "爱喝", "不吃", "不喝", "讨厌", "害怕", "怕",
    "不", "没", "很", "也", "还", "和", "与", "及", "并", "就",
    "去", "看", "听", "玩", "做", "写", "买", "吃", "喝",
)
# 不会触发冲突仲裁的记忆类型：事件允许发生多次，残影和观察不参与事实取代
_NON_CONFLICT_KINDS: frozenset[str] = frozenset(
    {MemoryKind.EPISODIC.value, MemoryKind.OBSERVATION.value, MemoryKind.GIST.value}
)
# engine.remember() 会给这两类自动置 pinned=True（防衰减/防删除），
# 但偏好和关系在现实里仍可能翻转，因此只有手工置顶才免疫自动冲突仲裁。
_AUTO_PROTECTED_KINDS: frozenset[str] = frozenset(
    {MemoryKind.PREFERENCE.value, MemoryKind.RELATION.value}
)


def _is_manually_pinned(mem: Memory) -> bool:
    """区分「用户手工置顶」与「偏好/关系种类自动保护」。"""

    if not mem.pinned:
        return False
    if bool((mem.meta or {}).get("manual_pin")):
        return True
    return mem.kind.value not in _AUTO_PROTECTED_KINDS


def _normalize_predicate(predicate: str) -> str:
    """规范化谓语用于单值互斥判断。"""

    p = (predicate or "").strip().lower()
    if len(p) >= 3 and p[-1] in ("是", "为"):
        p = p[:-1]
    return p


def _is_single_value_predicate(predicate: str) -> bool:
    """判断谓语是否属于单值互斥属性。"""

    raw = (predicate or "").strip().lower()
    return raw in _SINGLE_VALUE_PREDICATES or _normalize_predicate(raw) in _SINGLE_VALUE_PREDICATES


def _split_predicate_polarity(predicate: str) -> tuple[bool, str]:
    """拆分结构化谓语的否定极性与词干，例如「不喜欢」→ (True, 「喜欢」)。"""

    p = (predicate or "").strip().lower()
    for neg in ("不再", "不会", "不能", "没有", "从未", "并不", "不是", "从不", "不", "没"):
        if p.startswith(neg) and len(p) > len(neg):
            return True, p[len(neg):]
    return False, p


def _same_fact_different_tail(a: str, b: str) -> bool:
    """两条内容像「同一单值属性的两个版本」。

    判据：**共同前缀包含明确的「主语 + 单值互斥谓语」，且结尾值不同**。

    - 「BotName住在杭州」vs「BotName住在上海」→ 前缀以单值谓语「住在」结尾 → 矛盾。
    - 「BotName住在北京朝阳区」vs「BotName住在北京海淀区」→ 谓语后短宾语前缀「北京」合法 → 矛盾。
    - 「Alice喜欢辣的食物」vs「Alice喜欢吃火锅」→ 谓语「喜欢」属多值累加 → 不矛盾。
    - 「Alice不吃肥肠」vs「Alice不吃香菜」→ 谓语「不吃」属多值累加 → 不矛盾。
    - 「Alice在做小红书账号」vs「Alice在备赛ProgrammingContest」→ 无单值谓语 → 不矛盾。
    """

    from .textutil import normalize

    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    common = 0
    while common < min(len(na), len(nb)) and na[common] == nb[common]:
        common += 1
    prefix = na[:common]
    tail_a, tail_b = na[common:], nb[common:]
    if not tail_a or not tail_b or tail_a == tail_b:
        return False

    for pred in _SINGLE_VALUE_TAIL_PREFIXES:
        idx = prefix.rfind(pred)
        if idx <= 0:
            continue
        obj_prefix = prefix[idx + len(pred):]
        # 情况 1：共同前缀恰好以单值谓语结尾
        if not obj_prefix:
            return True
        # 情况 2：单值谓语后有一小段相同宾语前缀（如「北京朝阳区」vs「北京海淀区」）
        if len(obj_prefix) <= 4 and not any(tok in obj_prefix for tok in _CLAUSE_BREAK_TOKENS):
            if not any(ch in tail_a or ch in tail_b for ch in (",", "，", ";", "；", "。")):
                return True
    return False


# 避免单字「非/别/无/未」误伤「非洲/特别/无限/未来」等正常词
_NEGATIONS = ("不再", "从未", "未曾", "并不", "不会", "不能", "不是", "没有", "从不", "不", "没")
_FALSE_NEG_WORDS = (
    "不错", "不少", "不断", "不管", "不仅", "不只", "不同", "不过",
    "不愧", "不如", "不时", "差不多", "好不好", "是不是", "能不能", "要不要",
    "不得不", "不好意思", "不客气", "不要紧", "不用谢",
)
_TIME_FILLERS = ("目前", "当前", "现在", "已经", "曾经", "以后", "之后", "最近", "如今", "现阶段")
_TIME_ANCHORS = (
    "前天", "昨天", "今天", "明天", "后天",
    "上周", "这周", "本周", "下周",
    "上个月", "这个月", "本月", "下个月",
    "去年", "今年", "明年",
)
_MODIFIER_PREFIXES: frozenset[str] = frozenset(
    {
        "喜欢", "爱", "很喜欢", "超喜欢", "非常喜欢", "特别喜欢", "挺喜欢", "比较喜欢",
        "一直", "总是", "经常", "平时", "原来", "以前", "习惯", "想要", "想",
        "喜欢去", "爱去",
    }
)


def _mask_false_negations(text: str) -> str:
    """屏蔽不含否定语义的固定搭配，防止其中的「不」字误触发极性翻转。"""

    out = text or ""
    for word in _FALSE_NEG_WORDS:
        out = out.replace(word, "")
    return out


def _extract_time_anchors(text: str) -> frozenset[str]:
    """提取句子中的明确时间锚点词。"""

    src = text or ""
    return frozenset(word for word in _TIME_ANCHORS if word in src)


def _strip_negations(text: str) -> str:
    """去掉否定词、非否定固定词、时间填充词及尾部语气词。"""

    from .textutil import normalize

    out = _mask_false_negations(text)
    for word in _TIME_FILLERS:
        out = out.replace(word, "")
    for word in _TIME_ANCHORS:
        out = out.replace(word, "")
    for word in _NEGATIONS:
        out = out.replace(word, "")
    out = normalize(out)
    return out.rstrip("了呢呀吧啊哦嘛")


def _has_negation(text: str) -> bool:
    """判断一句话里有没有真正的否定语义。"""

    masked = _mask_false_negations(text)
    return any(word in masked for word in _NEGATIONS)


def _polarity_conflict(a: str, b: str) -> bool:
    """同一件事，一边否定一边肯定 → 矛盾。

    最常见的「事实变了」：之前说「喜欢吃辣」，后来改口「现在不吃辣」。
    去掉否定词之后高度相似、且两边否定状态相反 → 认为是同一件事的两个版本。
    若两边携带不同时间锚点（如「今天没下雨」vs「明天会下雨」），则不判矛盾。
    """

    from .textutil import similarity

    if _has_negation(a) == _has_negation(b):
        return False
    anchors_a = _extract_time_anchors(a)
    anchors_b = _extract_time_anchors(b)
    if anchors_a and anchors_b and anchors_a != anchors_b:
        return False
    stripped_a = _strip_negations(a)
    stripped_b = _strip_negations(b)
    if not stripped_a or not stripped_b:
        return False
    if similarity(stripped_a, stripped_b) >= 0.68:
        return True
    # 短句兜底：「喜欢吃辣」vs「现在不吃辣」→ 去掉否定/时间词后
    # 仅允许前置差异是明确修饰/偏好词（绝不放行「小明」等任意主语差异）。
    shorter, longer = sorted((stripped_a, stripped_b), key=len)
    if len(shorter) >= 2 and longer.endswith(shorter):
        prefix_diff = longer[: len(longer) - len(shorter)]
        if prefix_diff in _MODIFIER_PREFIXES:
            return True
    return False


class MemoryStore:
    """记忆存储。线程安全（内部一把写锁）。"""

    def __init__(self, db_path: str, *, busy_timeout_ms: int = 5000, enable_fts: bool = True) -> None:
        self.db_path = str(db_path)
        self.enable_fts = bool(enable_fts)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=busy_timeout_ms / 1000.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        self._vec_cache: dict[tuple[str, tuple[str, ...], int], tuple[list[int], Any, int]] = {}
        self._vec_cache_max = 64
        self._dim_warned: set[tuple[str, int]] = set()
        self._migrate()

    def _invalidate_vec_cache(
        self, scope_key: Optional[str] = None, *, clear_all: bool = False
    ) -> None:
        """失效向量矩阵缓存。跨作用域变动或不确定归属时直接全清，杜绝脏读。"""

        with self._lock:
            if clear_all or not scope_key:
                self._vec_cache.clear()
                return
            stale_keys = [k for k in self._vec_cache if k[0] == scope_key]
            for k in stale_keys:
                self._vec_cache.pop(k, None)

    @property
    def vec_cache_size(self) -> int:
        with self._lock:
            return len(self._vec_cache)

    def _warn_dim_mismatch(self, recorded: str, actual_dim: int, skipped: int) -> None:
        """对嵌入维度不匹配发去重告警，提示运行 reembed_all。"""

        tag = (recorded or "unknown", int(actual_dim))
        if tag in self._dim_warned:
            return
        self._dim_warned.add(tag)
        _LOG.warning(
            "memfade 向量维度不匹配（已记录=%s，当前查询=%d，跳过=%d 条）；"
            "若已更换嵌入模型，请执行 reembed_all() 重建向量。",
            recorded or "未记录",
            actual_dim,
            skipped,
        )

    def embedding_signature(self) -> dict[str, Any]:
        """读取库中记录的嵌入模型与维度元数据。"""

        raw_dim = self.get_meta("embedding_dim")
        try:
            dim = int(raw_dim) if raw_dim else 0
        except (TypeError, ValueError):
            dim = 0
        return {
            "model": self.get_meta("embedding_model") or "",
            "dim": dim,
        }

    def count_mismatched_embedding(self, expected_dim: int) -> int:
        """统计字节长度与预期维度不符的脏向量行数。"""

        if expected_dim <= 0:
            return 0
        expected_bytes = int(expected_dim) * 4
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE embedding IS NOT NULL AND length(embedding) != ?",
                (expected_bytes,),
            ).fetchone()
        return int(row[0]) if row else 0

    def clear_embeddings(
        self,
        *,
        scope_key: Optional[str] = None,
        new_model: str = "",
        new_dim: int = 0,
    ) -> int:
        """清空向量并按需更新模型/维度元数据（重嵌专用）。"""

        with self._lock:
            if scope_key:
                cur = self._conn.execute(
                    "UPDATE memories SET embedding=NULL WHERE scope_key=?",
                    (scope_key,),
                )
            else:
                cur = self._conn.execute("UPDATE memories SET embedding=NULL")
            if new_model:
                self._conn.execute(
                    "INSERT INTO schema_meta(key, value) VALUES ('embedding_model', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (str(new_model),),
                )
            if new_dim > 0:
                self._conn.execute(
                    "INSERT INTO schema_meta(key, value) VALUES ('embedding_dim', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (str(int(new_dim)),),
                )
            self._conn.commit()
        self._dim_warned.clear()
        self._invalidate_vec_cache(clear_all=True)
        return int(cur.rowcount or 0)

    # ------------------------------------------------------------------ #
    # 基础设施
    # ------------------------------------------------------------------ #

    def _migrate(self) -> None:
        with self._lock:
            try:
                self._conn.executescript(_SCHEMA)
            except sqlite3.OperationalError:
                # 环境不支持 FTS5：降级为无全文索引模式，其余功能不受影响。
                schema = _SCHEMA.split("CREATE VIRTUAL TABLE")[0]
                self._conn.executescript(schema)
            self._migrate_columns()
            self._conn.execute("PRAGMA user_version = %d" % SCHEMA_VERSION)
            self._conn.commit()

    def _migrate_columns(self) -> None:
        """给老库补上缺列。

        ``CREATE TABLE IF NOT EXISTS`` 只会建新表，**不会给已有的表加列**——
        插件升级后新代码往老库里写新列，直接就报
        "table memories has no column named xxx"，插件直接起不来。
        所以这里比对建表语句与实际表结构，缺哪列补哪列。
        """

        try:
            rows = self._conn.execute("PRAGMA table_info(memories)").fetchall()
        except sqlite3.Error:
            return
        existing = {str(row[1]) for row in rows}
        if not existing:
            return
        for name, sql_type in _declared_columns().items():
            if name in existing:
                continue
            try:
                self._conn.execute(
                    'ALTER TABLE memories ADD COLUMN "%s" %s' % (name, sql_type)
                )
            except sqlite3.Error:
                # 已经有默认值/非空约束的列加不了——那就让调用方按老结构跑
                pass

    def get_meta(self, key: str) -> Optional[str]:
        """读取 schema_meta 键值对。"""

        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM schema_meta WHERE key=?", (str(key),)
            ).fetchone()
        return str(row[0]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        """写入 schema_meta 键值对。"""

        with self._lock:
            self._conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(key), str(value)),
            )
            self._conn.commit()

    @property
    def has_fts(self) -> bool:
        try:
            self._conn.execute("SELECT 1 FROM memories_fts LIMIT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #

    def add(self, memory: Memory, fts_tokens: str = "") -> int:
        """插入一条记忆，返回 id。"""

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO memories (
                    scope_key, kind, content, summary, importance, strength, anchor_at, status,
                    created_at, updated_at, last_recalled_at, recall_count, pinned, cross_scope,
                    subject, predicate, object, source, superseded_by, valid_from, valid_to,
                    content_hash, fts_tokens, meta, embedding
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    memory.scope_key,
                    memory.kind.value,
                    memory.content,
                    memory.summary,
                    memory.importance,
                    memory.strength,
                    memory.anchor_at,
                    memory.status.value,
                    memory.created_at,
                    memory.updated_at,
                    memory.last_recalled_at,
                    memory.recall_count,
                    int(memory.pinned),
                    int(memory.cross_scope),
                    memory.subject,
                    memory.predicate,
                    memory.object,
                    memory.source,
                    memory.superseded_by,
                    memory.valid_from,
                    memory.valid_to,
                    memory.content_hash,
                    fts_tokens,
                    json.dumps(memory.meta, ensure_ascii=False),
                    memory.embedding,
                ),
            )
            self._conn.commit()
            memory.id = int(cur.lastrowid or 0)
            self._invalidate_vec_cache(
                memory.scope_key, clear_all=bool(memory.cross_scope)
            )
            return memory.id

    def update(self, memory: Memory, fts_tokens: str = "") -> None:
        """整体更新一条记忆。

        ⚠ ``fts_tokens`` 留空时**自己算**。
        FTS5 的触发器靠这一列重建索引——传空串等于把这条记忆的索引清空，
        它从此**搜不到**了（内容还在库里，只是再也查不出来）。
        这种坑最难查，所以这里不给「忘记传」留机会。
        """

        if not fts_tokens:
            from .textutil import fts_text

            fts_tokens = fts_text(memory.content)

        with self._lock:
            self._conn.execute(
                """
                UPDATE memories SET
                    scope_key=?, kind=?, content=?, summary=?, importance=?, strength=?, anchor_at=?,
                    status=?, created_at=?, updated_at=?, last_recalled_at=?, recall_count=?, pinned=?,
                    cross_scope=?, subject=?, predicate=?, object=?, source=?, superseded_by=?,
                    valid_from=?, valid_to=?, content_hash=?, fts_tokens=?, meta=?, embedding=?
                WHERE id=?
                """,
                (
                    memory.scope_key,
                    memory.kind.value,
                    memory.content,
                    memory.summary,
                    memory.importance,
                    memory.strength,
                    memory.anchor_at,
                    memory.status.value,
                    memory.created_at,
                    memory.updated_at,
                    memory.last_recalled_at,
                    memory.recall_count,
                    int(memory.pinned),
                    int(memory.cross_scope),
                    memory.subject,
                    memory.predicate,
                    memory.object,
                    memory.source,
                    memory.superseded_by,
                    memory.valid_from,
                    memory.valid_to,
                    memory.content_hash,
                    fts_tokens,
                    json.dumps(memory.meta, ensure_ascii=False),
                    memory.embedding,
                    memory.id,
                ),
            )
            self._conn.commit()
            self._invalidate_vec_cache(clear_all=True)

    def delete(self, memory_id: int, *, cascade_observations: bool = True) -> bool:
        """物理删除。默认级联通知引用该条目的观察结论待复核。"""

        target = self.get(int(memory_id)) if cascade_observations else None
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories WHERE id=?", (int(memory_id),))
            self._conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            self._invalidate_vec_cache(
                target.scope_key if target is not None else None,
                clear_all=(target is None or bool(target.cross_scope)),
            )
        if deleted and target is not None and target.kind != MemoryKind.OBSERVATION:
            self.invalidate_derived_observations(
                target.scope_key, int(memory_id), reason="deleted"
            )
        return deleted

    def relink_derived_source(self, scope_key: str, old_id: int, new_id: int) -> int:
        """去重合并时，将观察佐证链里的 ``old_id`` 重映射为 ``new_id``，避免误标失效。"""

        old_int, new_int = int(old_id), int(new_id)
        if old_int == new_int:
            return 0
        observations = self.iter_owned_scope(
            scope_key,
            statuses=("active", "fading", "gisted"),
            kinds=[MemoryKind.OBSERVATION.value],
            limit=500,
        )
        updated_count = 0
        now = time.time()
        for obs in observations:
            meta = dict(obs.meta or {})
            derived = meta.get("derived_from")
            if not isinstance(derived, list):
                continue
            int_ids: list[int] = []
            changed = False
            seen: set[int] = set()
            for item in derived:
                try:
                    sid = int(item)
                except (TypeError, ValueError):
                    continue
                if sid == old_int:
                    sid = new_int
                    changed = True
                if sid not in seen:
                    seen.add(sid)
                    int_ids.append(sid)
            if not changed:
                continue
            int_ids.sort()
            meta["derived_from"] = int_ids
            obs.meta = meta
            obs.updated_at = now
            self.update(obs)
            updated_count += 1
        return updated_count

    def invalidate_derived_observations(
        self,
        scope_key: str,
        source_id: int,
        *,
        reason: str = "changed",
        replaced_by: Optional[int] = None,
        now: Optional[float] = None,
    ) -> int:
        """当源记忆被删/归档/修改/取代时，级联标记依赖它的观察结论待复核并适度降权。

        - 不物理删除观察（保留证据链可审计）；
        - 剩 <2 条未变动有效源时，非手工置顶的观察降至 ``FADING``（strength<=0.45）；
        - 仍剩 >=2 条时，保留原档位并温和降权（strength<=0.65），等待下轮 reflect 重算。
        """

        sid_int = int(source_id)
        ts = float(now if now is not None else time.time())
        observations = self.iter_owned_scope(
            scope_key,
            statuses=("active", "fading", "gisted"),
            kinds=[MemoryKind.OBSERVATION.value],
            limit=500,
        )
        affected = 0
        for obs in observations:
            if obs.id == sid_int:
                continue
            meta = dict(obs.meta or {})
            raw_derived = meta.get("derived_from")
            if not isinstance(raw_derived, list):
                continue
            derived_ids: list[int] = []
            for item in raw_derived:
                try:
                    derived_ids.append(int(item))
                except (TypeError, ValueError):
                    continue
            if sid_int not in derived_ids:
                continue

            stale_set: set[int] = set()
            for item in meta.get("stale_sources") or []:
                try:
                    stale_set.add(int(item))
                except (TypeError, ValueError):
                    continue
            stale_set.add(sid_int)
            meta["stale_sources"] = sorted(stale_set)
            meta["needs_review"] = True
            meta["review_reason"] = str(reason)
            if replaced_by is not None:
                rep_map = dict(meta.get("stale_replaced_by") or {})
                rep_map[str(sid_int)] = int(replaced_by)
                meta["stale_replaced_by"] = rep_map

            # 统计剩余仍处于 active/fading 且未标记为变动的有效源数
            remaining_ids = [i for i in derived_ids if i not in stale_set]
            alive_count = 0
            if remaining_ids:
                for src in self.get_many(remaining_ids):
                    if src.status in (MemoryStatus.ACTIVE, MemoryStatus.FADING):
                        alive_count += 1

            obs.meta = meta
            obs.updated_at = ts
            if not _is_manually_pinned(obs):
                if alive_count < 2:
                    obs.strength = min(float(obs.strength), 0.45)
                    if obs.status is MemoryStatus.ACTIVE:
                        obs.status = MemoryStatus.FADING
                else:
                    obs.strength = min(float(obs.strength), 0.65)
            self.update(obs)
            affected += 1
        return affected

    # ------------------------------------------------------------------ #
    # 读取
    # ------------------------------------------------------------------ #

    def get(self, memory_id: int) -> Optional[Memory]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE id=?", (int(memory_id),)).fetchone()
        return _row_to_memory(row) if row else None

    def get_many(self, ids: Iterable[int]) -> list[Memory]:
        id_list = [int(i) for i in ids]
        if not id_list:
            return []
        placeholders = ",".join("?" * len(id_list))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories WHERE id IN ({placeholders})", id_list
            ).fetchall()
        by_id = {int(r["id"]): _row_to_memory(r) for r in rows}
        return [by_id[i] for i in id_list if i in by_id]

    def find_by_hash(self, content_hash: str, scope_key: str) -> Optional[Memory]:
        """按归一化哈希找完全相同的记忆（精确去重）。"""

        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE content_hash=? AND (scope_key=? OR cross_scope=1) "
                "ORDER BY id LIMIT 1",
                (content_hash, scope_key),
            ).fetchone()
        return _row_to_memory(row) if row else None

    def find_by_spo(
        self,
        scope_key: str,
        subject: str,
        predicate: str,
        object_value: str,
    ) -> Optional[Memory]:
        """按 (谁, 怎么样, 什么) 找同一条事实。

        这是比文本相似度更硬的去重依据：
        「Alice已经开始玩《影之刃零》」和「Alice已经在玩《影之刃零》」
        文本 Dice 只有 0.706（够不着 0.82 的阈值），
        但拆成三元组是同一个 (Alice, 玩, 影之刃零) → 是同一条。
        """

        if not (subject and predicate and object_value):
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE scope_key=? AND subject=? AND predicate=? AND object=? "
                "ORDER BY id LIMIT 1",
                (scope_key, subject, predicate, object_value),
            ).fetchone()
        return _row_to_memory(row) if row else None

    def iter_scope(
        self,
        scope_key: str,
        *,
        statuses: Optional[Sequence[str]] = None,
        kinds: Optional[Sequence[str]] = None,
        limit: int = 500,
    ) -> list[Memory]:
        """按作用域取记忆（用于整理、去重、冲突检测）。"""

        clauses = ["(scope_key=? OR cross_scope=1)"]
        params: list[Any] = [scope_key]
        if statuses:
            clauses.append("status IN (" + ",".join("?" * len(statuses)) + ")")
            params.extend(statuses)
        if kinds:
            clauses.append("kind IN (" + ",".join("?" * len(kinds)) + ")")
            params.extend(kinds)
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY id LIMIT ?", params
            ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def iter_owned_scope(
        self,
        scope_key: str,
        *,
        statuses: Optional[Sequence[str]] = None,
        kinds: Optional[Sequence[str]] = None,
        limit: int = 500,
        order_by: str = "id",
    ) -> list[Memory]:
        """只取当前作用域**拥有**的记忆——不包含 cross_scope 共享条目。

        用于维护操作（去重、合并、淘汰、冲突仲裁）：这些操作只能改动自己
        会话里的记忆，不能碰别的会话共享过来的条目——否则 A 会话的 trim
        会把 B 会话共享来的记忆也算进配额甚至直接删掉。

        ``order_by`` 允许 ``"id"`` 或 ``"updated_at DESC"``，reflect 等需要
        按时间排序的场景可以直接在 SQL 层分页，避免 Python 侧截断漏掉新记录。
        """

        clauses = ["scope_key=?"]
        params: list[Any] = [scope_key]
        if statuses:
            clauses.append("status IN (" + ",".join("?" * len(statuses)) + ")")
            params.extend(statuses)
        if kinds:
            clauses.append("kind IN (" + ",".join("?" * len(kinds)) + ")")
            params.extend(kinds)
        _VALID_ORDER = {"id": "id", "updated_at DESC": "updated_at DESC", "updated_at": "updated_at"}
        order_col = _VALID_ORDER.get(order_by, "id")
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY {order_col} LIMIT ?",
                params,
            ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def iter_maintenance(self, limit: int = 2000) -> list[Memory]:
        """待维护的记忆：非终态、未置顶。"""

        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE status NOT IN ('archived','superseded') AND pinned=0 "
                "ORDER BY updated_at ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def iter_archived(self, older_than: float, limit: int = 500) -> list[Memory]:
        """归档超过指定时长的记忆（供物理清理用）。"""

        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE status='archived' AND updated_at < ? LIMIT ?",
                (float(older_than), int(limit)),
            ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def iter_all(self, limit: int = 200, statuses: Optional[Sequence[str]] = None) -> list[Memory]:
        """列出全部作用域的记忆（管理视角，WebUI 用）。

        ⚠ 这是**唯一**一条不按作用域过滤的读取路径，
        只给管理员界面用；对 Bot 而言永远不该走这条。
        """

        clauses: list[str] = []
        params: list[Any] = []
        if statuses:
            clauses.append("status IN (" + ",".join("?" * len(statuses)) + ")")
            params.extend(statuses)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories {where} ORDER BY updated_at DESC LIMIT ?", params
            ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def count(self, scope_key: Optional[str] = None) -> int:
        with self._lock:
            if scope_key is None:
                row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE scope_key=? OR cross_scope=1", (scope_key,)
                ).fetchone()
        return int(row[0]) if row else 0

    def status_counts(self, scope_key: Optional[str] = None) -> dict[str, int]:
        with self._lock:
            if scope_key is None:
                rows = self._conn.execute(
                    "SELECT status, COUNT(*) FROM memories GROUP BY status"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT status, COUNT(*) FROM memories WHERE scope_key=? OR cross_scope=1 "
                    "GROUP BY status",
                    (scope_key,),
                ).fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def scope_counts(self) -> list:
        """每个作用域的记忆条数，按条数降序。

        管理界面用：默认展示记忆最多的那个会话。
        """

        with self._lock:
            rows = self._conn.execute(
                "SELECT scope_key, COUNT(*) n FROM memories GROUP BY scope_key ORDER BY n DESC"
            ).fetchall()
        return [(str(r[0]), int(r[1])) for r in rows]

    def clear_scope(self, scope_key: str) -> int:
        """清空一个作用域的记忆，返回清掉多少条。

        全文索引有触发器跟着主表走，删主表行索引会自动清掉。
        """

        with self._lock:
            count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE scope_key = ?", (scope_key,)
                ).fetchone()[0]
            )
            self._conn.execute("DELETE FROM memories WHERE scope_key = ?", (scope_key,))
            self._conn.commit()
        self._invalidate_vec_cache(clear_all=True)
        return count
    def search_substring(
        self,
        terms: Sequence[str],
        scope_key: str,
        *,
        limit: int = 40,
        kinds: Optional[Sequence[str]] = None,
        statuses: Optional[Sequence[str]] = None,
        include_archived: bool = False,
    ) -> list[tuple[int, float]]:
        """按「内容里含有这些字」找记忆。返回 [(memory_id, 命中率)]。

        为什么不用 FTS：全文索引里存的是二元组，查询「辣」是**一个**词，
        而「BotName喜欢辣的食物」的二元组是「欢辣」「辣的」——永远对不上。
        把单字也塞进同一个 FTS 表又会污染 BM25 的长度归一化
        （长记忆被压得更狠，重要的长约定会被短条目反超）。

        所以单字查询单独走 LIKE：语义直白——「内容里有没有这个字」。
        命中率 = 命中的字数 / 查询的字数，用来区分「对上两个字」和
        「只对上一个字」。
        """

        terms = [t for t in dict.fromkeys(terms or ()) if t]
        if not terms:
            return []

        clauses = ["(m.scope_key=? OR m.cross_scope=1)"]
        params: list[Any] = [scope_key]
        if not include_archived:
            clauses.append("m.status NOT IN ('archived','superseded')")
        else:
            clauses.append("m.status IN ('archived','gisted','fading','active')")
        if kinds:
            clauses.append("m.kind IN (" + ",".join("?" * len(kinds)) + ")")
            params.extend(kinds)
        if statuses:
            clauses.append("m.status IN (" + ",".join("?" * len(statuses)) + ")")
            params.extend(statuses)

        # LIKE 的通配符要转义，否则查询里带 % 或 _ 会被当成模式。
        patterns = ["%" + t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%" for t in terms]
        where = " OR ".join("m.content LIKE ? ESCAPE '\\'" for _ in patterns)
        params.extend(patterns)
        params.append(int(limit))
        try:
            with self._lock:
                rows = self._conn.execute(
                    f"""
                    SELECT m.id AS mid, m.content AS content
                    FROM memories m
                    WHERE {' AND '.join(clauses)} AND ({where})
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
        except sqlite3.OperationalError:
            return []

        out: list[tuple[int, float]] = []
        for row in rows:
            content = str(row["content"] or "")
            hit = sum(1 for t in terms if t in content)
            # 多字查询要**每个字都命中**才算数：
            # 「晚安」只对上「网络安全」里的「安」——那不是相关，是巧合。
            # 单字查询没得挑，命中就算。
            if len(terms) > 1 and hit < len(terms):
                continue
            out.append((int(row["mid"]), hit / float(len(terms))))
        out.sort(key=lambda item: item[1], reverse=True)
        return out

    # ------------------------------------------------------------------ #
    # 检索通道
    # ------------------------------------------------------------------ #

    def search_fts(
        self,
        query: str,
        scope_key: str,
        *,
        limit: int = 40,
        kinds: Optional[Sequence[str]] = None,
        statuses: Optional[Sequence[str]] = None,
        include_archived: bool = False,
    ) -> list[tuple[int, float]]:
        """BM25 全文检索。返回 [(memory_id, 归一化分数)]，分数越大越相关。"""

        if not self.has_fts or not query:
            return []
        from .textutil import query_terms

        # ⚠ 查询侧要滤掉「在的」「的是」这种全虚词二元组：
        # 它们几乎出现在每一句中文里，拿它们检索等于跟整本语料库匹配。
        terms, _uni = query_terms(query)
        if not terms:
            return []
        # ⚠ 必须用 OR：FTS5 里空格分隔的多个词是**隐式 AND**，
        # 「还记得炸鸡吗」会变成「还记 AND 记得 AND 得炸 AND 炸鸡 AND 鸡吗」，
        # 几乎查不到任何东西。OR 之后由 BM25 按命中词数排序。
        match_expr = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))
        clauses = ["(m.scope_key=? OR m.cross_scope=1)"]
        if not include_archived:
            clauses.append("m.status NOT IN ('archived','superseded')")
        else:
            # 只把「已归档」捞回来；被取代的（矛盾事实）永远不回来。
            clauses.append("m.status IN ('archived','gisted','fading','active')")
        params: list[Any] = [scope_key]
        if kinds:
            clauses.append("m.kind IN (" + ",".join("?" * len(kinds)) + ")")
            params.extend(kinds)
        if statuses:
            clauses.append("m.status IN (" + ",".join("?" * len(statuses)) + ")")
            params.extend(statuses)
        params.append(int(limit))
        try:
            with self._lock:
                rows = self._conn.execute(
                    f"""
                    SELECT f.mem_id AS mid, bm25(memories_fts) AS rank
                    FROM memories_fts f
                    JOIN memories m ON m.id = f.mem_id
                    WHERE memories_fts MATCH ? AND {' AND '.join(clauses)}
                    ORDER BY rank LIMIT ?
                    """,
                    [match_expr, *params],
                ).fetchall()
        except sqlite3.OperationalError:
            return []
        # bm25() 返回负数，越小越相关；取反后归一化到 [0,1]
        raw = [(-float(r["rank"]), int(r["mid"])) for r in rows]
        return _normalize_pairs(raw)

    def search_vector(
        self,
        vector: Sequence[float],
        scope_key: str,
        *,
        limit: int = 40,
        kinds: Optional[Sequence[str]] = None,
        min_gap: float = 0.0,
    ) -> list[tuple[int, float]]:
        """余弦相似度检索。

        ``min_gap``：**要比「这批记忆之间的典型相似度」高出多少**才算命中。

        为什么需要它：嵌入模型对**任何**文本都有 0.4~0.55 的基础相似度
        （本机 text-embedding-v3 实测），不设门槛的话，
        哪怕用户说「今天天气真好啊」也会捞回一批记忆塞进上下文——
        那正是「总提旧事」的老毛病。

        门槛取「中位数 + min_gap」而不是一个固定的余弦值：
        不同模型的基准相似度差得很远（有的模型什么都是 0.8），
        **相对于本批记忆的中位数**才是能跨模型用的量。

        实测（40 条真实记忆）：
          相关查询的「最佳 − 中位」= 0.13~0.41
          无关查询的「最佳 − 中位」= 0.08~0.14
        → 0.15 能把两类分开。
        """

        if not vector:
            return []
        query_dim = len(vector)
        kinds_key = tuple(sorted(str(k) for k in kinds)) if kinds else ()
        cache_key = (scope_key, kinds_key, query_dim)

        with self._lock:
            cached = self._vec_cache.get(cache_key)
        if cached is None:
            clauses = [
                "(scope_key=? OR cross_scope=1)",
                "status NOT IN ('archived','superseded')",
                "embedding IS NOT NULL",
            ]
            params: list[Any] = [scope_key]
            if kinds_key:
                clauses.append("kind IN (" + ",".join("?" * len(kinds_key)) + ")")
                params.extend(kinds_key)
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT id, embedding FROM memories WHERE {' AND '.join(clauses)}", params
                ).fetchall()
            row_ids: list[int] = []
            vecs: list[list[float]] = []
            skipped = 0
            for row in rows:
                vec = unpack_vector(row["embedding"])
                if vec and len(vec) == query_dim:
                    row_ids.append(int(row["id"]))
                    vecs.append(vec)
                elif vec:
                    skipped += 1
            if skipped > 0:
                sig = self.embedding_signature()
                self._warn_dim_mismatch(
                    f"{sig['model']}:{sig['dim']}" if sig["model"] else str(sig["dim"]),
                    query_dim,
                    skipped,
                )
            if _np is not None and vecs:
                mat = _np.asarray(vecs, dtype="float32")
                row_norms = _np.linalg.norm(mat, axis=1, keepdims=True)
                row_norms[row_norms == 0] = 1.0
                mat = mat / row_norms
                cached = (row_ids, mat, skipped)
            elif vecs:
                unit_vecs: list[list[float]] = []
                for vec in vecs:
                    vnorm = math.sqrt(sum(v * v for v in vec)) or 1.0
                    unit_vecs.append([v / vnorm for v in vec])
                cached = (row_ids, unit_vecs, skipped)
            else:
                cached = ([], None, skipped)
            with self._lock:
                if len(self._vec_cache) >= self._vec_cache_max:
                    oldest_key = next(iter(self._vec_cache))
                    self._vec_cache.pop(oldest_key, None)
                self._vec_cache[cache_key] = cached

        row_ids, mat_or_vecs, _skipped = cached
        if not row_ids or mat_or_vecs is None:
            return []

        if _np is not None:
            q = _np.asarray(list(vector), dtype="float32")
            qnorm = float(_np.linalg.norm(q))
            if qnorm == 0.0:
                return []
            sims = mat_or_vecs @ (q / qnorm)
            scored = [(float(s), mid) for mid, s in zip(row_ids, sims)]
        else:
            qnorm = math.sqrt(sum(v * v for v in vector)) or 1.0
            q_unit = [float(v) / qnorm for v in vector]
            scored = [
                (sum(a * b for a, b in zip(vec, q_unit)), mid)
                for mid, vec in zip(row_ids, mat_or_vecs)
            ]
        if not scored:
            return []
        if min_gap > 0:
            # 门槛：要比这批记忆的**中位相似度**高出 min_gap 才算命中。
            scored.sort(reverse=True)
            sims = [s for s, _ in scored]
            baseline = _median(sims)
            floor = baseline + float(min_gap)
            scored = [(s, mid) for s, mid in scored if s >= floor]
            if not scored:
                return []
        scored.sort(reverse=True)
        return _normalize_pairs(scored[: int(limit)])

    def recent(
        self,
        scope_key: str,
        *,
        limit: int = 10,
        kinds: Optional[Sequence[str]] = None,
    ) -> list[tuple[int, float]]:
        """最近写入的记忆（保证「刚聊完的事」一定进得去）。"""

        clauses = ["(scope_key=? OR cross_scope=1)", "status NOT IN ('archived','superseded')"]
        params: list[Any] = [scope_key]
        if kinds:
            clauses.append("kind IN (" + ",".join("?" * len(kinds)) + ")")
            params.extend(kinds)
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id FROM memories WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        ids = [int(r["id"]) for r in rows]
        if not ids:
            return []
        # 越新分越高（线性映射到 (0,1]）
        return [(mid, (i + 1) / len(ids)) for i, mid in enumerate(ids)]

    def set_embedding(
        self, memory_id: int, vector: Sequence[float], *, model: str = ""
    ) -> None:
        vec_list = list(vector)
        actual_dim = len(vec_list)
        if actual_dim <= 0:
            return
        with self._lock:
            self._conn.execute(
                "UPDATE memories SET embedding=? WHERE id=?",
                (pack_vector(vec_list), int(memory_id)),
            )
            recorded_dim_raw = self._conn.execute(
                "SELECT value FROM schema_meta WHERE key='embedding_dim'"
            ).fetchone()
            recorded_dim = int(recorded_dim_raw[0]) if recorded_dim_raw and recorded_dim_raw[0] else 0
            if recorded_dim == 0:
                self._conn.execute(
                    "INSERT INTO schema_meta(key, value) VALUES ('embedding_dim', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (str(actual_dim),),
                )
                if model:
                    self._conn.execute(
                        "INSERT INTO schema_meta(key, value) VALUES ('embedding_model', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (str(model),),
                    )
            elif recorded_dim != actual_dim:
                self._warn_dim_mismatch(str(recorded_dim), actual_dim, 1)
            self._conn.commit()
        self._invalidate_vec_cache(clear_all=True)

    def list_without_embedding(self, limit: int = 200) -> list:
        """还没向量的记忆（补向量用）。"""

        with self._lock:
            rows = self._conn.execute(
                "SELECT id, content FROM memories WHERE embedding IS NULL "
                "ORDER BY id LIMIT ?",
                (int(limit),),
            ).fetchall()
        return rows

    def count_without_embedding(self) -> int:
        """还有多少条没有向量。"""

        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE embedding IS NULL"
            ).fetchone()
        return int(row[0]) if row else 0

    def find_conflicts(self, scope_key: str, *, limit: int = 500) -> list[tuple[Memory, Memory]]:
        """找出互相矛盾的记忆对 ``(older, newer)``。

        设计原则——宁可漏掉模糊疑似冲突，也绝不误杀多值偏好、事件或置顶记忆：

        1. **排除项**：跳过 ``episodic``（多次事件并存）、``observation``（走佐证级联）
           与 ``gist``；置顶记忆（``pinned=True``）绝不作为被取代方。
        2. **结构化单值互斥**：仅对单值谓语（住在/职业/生日/学校/身高……）
           在同 ``(subject, predicate)`` 下比较不同 ``object``。
        3. **结构化极性互反**：即使是多值谓语（喜欢/不喜欢、吃/不吃），
           同 ``(subject, 谓语词干, object)`` 且极性相反也判为矛盾。
        4. **内容兜底**：当至少一方缺完整结构化三元组时，
           检查是否匹配「主语+单值谓语+不同值」或「严格极性翻转」。
        """

        raw_rows = self.iter_owned_scope(scope_key, statuses=("active", "fading"), limit=limit)
        rows = [m for m in raw_rows if m.kind.value not in _NON_CONFLICT_KINDS]
        rows.sort(key=lambda m: (m.created_at, m.id))

        pairs: list[tuple[Memory, Memory]] = []
        older_seen: set[int] = set()

        def _record(older: Memory, newer: Memory) -> None:
            if older.id == newer.id or _is_manually_pinned(older) or older.id in older_seen:
                return
            pairs.append((older, newer))
            older_seen.add(older.id)

        # 1. 结构化单值互斥
        sv_buckets: dict[tuple[str, str], list[Memory]] = {}
        # 2. 结构化极性互反（多值谓语如「喜欢」vs「不喜欢」）
        pol_buckets: dict[tuple[str, str, str], list[Memory]] = {}
        for mem in rows:
            subj = (mem.subject or "").strip().lower()
            pred = (mem.predicate or "").strip()
            obj = (mem.object or "").strip().lower()
            if not subj or not pred or not obj:
                continue
            if _is_single_value_predicate(pred):
                sv_buckets.setdefault((subj, _normalize_predicate(pred)), []).append(mem)
            _, stem = _split_predicate_polarity(pred)
            if stem:
                pol_buckets.setdefault((subj, stem, obj), []).append(mem)

        for group in sv_buckets.values():
            if len(group) < 2:
                continue
            group.sort(key=lambda m: (m.created_at, m.id))
            for i in range(len(group) - 1):
                older, newer = group[i], group[i + 1]
                if older.object.strip().lower() != newer.object.strip().lower():
                    _record(older, newer)

        for group in pol_buckets.values():
            if len(group) < 2:
                continue
            group.sort(key=lambda m: (m.created_at, m.id))
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    older, newer = group[i], group[j]
                    neg_a, _ = _split_predicate_polarity(older.predicate)
                    neg_b, _ = _split_predicate_polarity(newer.predicate)
                    if neg_a != neg_b:
                        _record(older, newer)
                        break

        # 3. 兜底：至少一方缺完整结构化三元组时按内容规则再扫一遍
        for i in range(len(rows)):
            older = rows[i]
            if _is_manually_pinned(older) or older.id in older_seen:
                continue
            older_has_sp = bool((older.subject or "").strip() and (older.predicate or "").strip())
            for j in range(i + 1, len(rows)):
                newer = rows[j]
                newer_has_sp = bool((newer.subject or "").strip() and (newer.predicate or "").strip())
                if older_has_sp and newer_has_sp:
                    continue  # 双方都已具备结构化字段，走上面的结构化判定
                if _same_fact_different_tail(older.content, newer.content) or _polarity_conflict(
                    older.content, newer.content
                ):
                    _record(older, newer)
                    break
        return pairs

    def mark_superseded(
        self,
        memory_id: int,
        superseded_by: int,
        *,
        respect_manual_pin: bool = False,
        valid_to: Optional[float] = None,
    ) -> bool:
        """标记为被取代。原文保留做证据链，自动填入 ``valid_to`` 并级联提醒观察待复核。"""

        current = self.get(int(memory_id))
        if current is None:
            return False
        if respect_manual_pin and _is_manually_pinned(current):
            return False
        ts = time.time()
        end_ts = valid_to
        if end_ts is None and current.valid_to is None:
            newer = self.get(int(superseded_by))
            end_ts = newer.created_at if (newer is not None and newer.created_at) else ts
        elif end_ts is None:
            end_ts = current.valid_to

        with self._lock:
            cur = self._conn.execute(
                "UPDATE memories SET status=?, superseded_by=?, valid_to=?, updated_at=? WHERE id=?",
                (
                    MemoryStatus.SUPERSEDED.value,
                    int(superseded_by),
                    end_ts,
                    ts,
                    int(memory_id),
                ),
            )
            self._conn.commit()
            ok = cur.rowcount > 0
        if ok:
            self._invalidate_vec_cache(
                current.scope_key, clear_all=bool(current.cross_scope)
            )
        if ok and current.kind != MemoryKind.OBSERVATION:
            self.invalidate_derived_observations(
                current.scope_key,
                int(memory_id),
                reason="superseded",
                replaced_by=int(superseded_by),
                now=ts,
            )
        return ok

