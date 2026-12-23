"""memfade · MaiBot 适配器。

## 设计要点

**不要求用户配任何 API key。** 抽取用的 LLM 与向量模型都走宿主自己的
（``ctx.llm.generate`` / ``ctx.llm.embed``），跟 MaiBot 的模型配置保持一致。
用户已经在 MaiBot 里配好的模型，这里直接复用。

**注入时机选在 ``chat.receive.after_process``。**
这个 hook 在入站消息完成文本解析之后、回复生成之前触发：

* 太早（before_process）拿不到干净的纯文本；
* 太晚（after_send / post_send）这一轮的回复已经生成完了，记忆进不去。

**注入走 ``ctx.maisaka.context.append``**，聊天键用 ``message.session_id``
——MaiBot 的 Maisaka 运行时正是按这个键取会话历史的。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from maibot_sdk import API, Command, Field, HookHandler, MaiBotPlugin, PluginConfigBase, Tool
from maibot_sdk.types import ErrorPolicy, HookMode, HookOrder

# 插件既可以以「已安装的 memfade 包」方式运行，也可以自带一份核心源码。
# 后者是 MaiBot 插件的常态（宿主没有插件依赖安装机制），所以两种都要能导入。
#
# 注意：必须**先**把插件自身目录插到 sys.path 最前面。
# 宿主加载插件时会把 plugins/ 目录塞进 sys.path，如果插件目录恰好就叫
# memfade，宿主的 plugins/memfade/ 会把本目录当成同名包，
# 于是 `from memfade import ...` 拿到的是插件目录而不是核心包。
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:  # pragma: no cover - 取决于部署形态
    from memfade import (
        MemoryDraft,
        MemoryEngine,
        MemoryKind,
        MemFadeConfig,
        Scope,
        check_remember_request,
    )
    from memfade.textutil import split_repair_request
except ImportError:  # pragma: no cover
    from memfade import (
        MemoryDraft,
        MemoryEngine,
        MemoryKind,
        MemFadeConfig,
        Scope,
        check_remember_request,
    )
    from memfade.textutil import split_repair_request

# ⚠ **副本校验**（放在 import 之后、try 之外）：
# 同进程里若已有别的 `memfade` 副本（另一个插件也带了一份 memfade/ 目录），
# `sys.modules` 会直接返回那一份——问题不是版本不同，而是
# **两份不同的类对象**：MemoryKind 是 str Enum，两份副本之间 `==` 相等
# 但 `is` 不相等，而核心里有多处 `is MemoryKind.X` 的身份比较，
# 会静默走错分支。
# 宁可明确报错，也不要静默用错版本。
#
# 认得两条路径：适配器自带的副本，以及**开发树里的源码副本**
# （跑测试时 `import memfade` 解析到的是仓库根目录那一份——
# 那是同一份代码，只是另一处拷贝；见 tests/test_vendored_sync.py
# 守着两者始终一致）。
_memfade_module = sys.modules.get("memfade")
_memfade_resolved = os.path.abspath(getattr(_memfade_module, "__file__", "") or "")
_memfade_ok = {
    os.path.join(_HERE, "memfade", "__init__.py"),
    os.path.join(
        os.path.dirname(os.path.dirname(_HERE)), "memfade", "__init__.py"
    ),
}
if _memfade_module is None or _memfade_resolved not in _memfade_ok:
    raise RuntimeError(
        "memfade 核心副本解析到了别的路径（%s），拒绝以错误版本运行。"
        "同一进程里只能有一份 memfade 副本——把另一个插件目录改名即可。"
        % getattr(_memfade_module, "__file__", "?")
    )


PLUGIN_ID = "memfade.memory"
SOURCE_KIND = "plugin:memfade"

from memfade_adapter.clients import HostEmbeddingClient, HostLLMClient
from memfade_adapter.commands import (
    handle_cmd_forget,
    handle_cmd_memory,
    handle_cmd_remember,
)
from memfade_adapter.config import (
    FadeSectionConfig,
    MaintenanceSectionConfig,
    MemFadePluginConfig,
    MemorySectionConfig,
    PluginSectionConfig,
    build_engine_config as _build_engine_config_impl,
    host_bot_names as _host_bot_names_impl,
    self_names as _self_names_impl,
)
from memfade_adapter.panel_api import (
    api_canonicalize,
    api_clear_scope,
    api_consolidate,
    api_curve,
    api_delete_memory,
    api_do_search,
    api_edit_memory,
    api_export,
    api_extract_check,
    api_import,
    api_overview,
    api_quality,
    api_search,
    api_selfcheck,
    api_stats,
    api_why,
    busiest_scope_id,
    canonicalize_chunked,
)


def _host_bot_names() -> List[str]:
    """从宿主配置里读机器人自己的名字。"""

    return _host_bot_names_impl(_HERE)


def _self_names(plugin: "MemFadePlugin") -> List[str]:
    """机器人自己的名字：配置里写的优先，否则自动读宿主配置。"""

    return _self_names_impl(plugin, _HERE)


def _build_engine_config(plugin: "MemFadePlugin", db_path: str) -> MemFadeConfig:
    """把插件配置翻译成核心配置。"""

    return _build_engine_config_impl(plugin, db_path, _HERE)


class MemFadePlugin(MaiBotPlugin):
    """记忆淡化插件。"""

    config_model = MemFadePluginConfig

    def __init__(self) -> None:
        super().__init__()
        self._engine: Optional[MemoryEngine] = None
        self._buffer: Dict[str, List[Dict[str, Any]]] = {}
        self._buffer_at: Dict[str, float] = {}
        """每个会话最后一次收到消息的时间，用来判断「安静下来了」。"""

        self._buffer_path = ""
        """待抽取消息的落盘位置。

        缓冲只在内存里的话，宿主一重启（改配置、崩溃、更新），
        攒到一半还没抽的记忆就**丢了**——记忆插件最不该有的失败。
        """

        self._scopes: set[str] = set()
        """见过的会话键，后台整理任务要遍历。"""

        self._counter: Dict[str, int] = {}
        self._last_maintain: float = 0.0
        self._maintain_task: Optional[asyncio.Task] = None
        self._maintain_ticks: int = 0
        """后台维护循环的心跳次数。用来确认循环真的在跑。"""
        self._last_search: List[Dict[str, Any]] = []
        self._last_explain: List[Dict[str, Any]] = []
        self._extract_tasks: set = set()
        """后台抽取任务。抽取要等 LLM，不能让它挡住主人的回复。"""
        self._recent_user_text: Dict[str, str] = {}
        """每个会话最近一条用户消息——回复器钩子拿不到 items，用它做检索词。"""

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #

    async def on_load(self) -> None:
        """插件加载：建引擎、起整理任务。"""

        self._rebuild_engine()
        await self._check_competing_memory()
        self._load_buffer()
        self._maintain_task = asyncio.create_task(self._maintenance_loop())

    async def on_unload(self) -> None:
        """插件卸载：收尾。"""

        self._save_buffer()
        # 后台抽取任务还在等 LLM 的话，别让它们在引擎关掉之后还往里写。
        for task in list(self._extract_tasks):
            task.cancel()
        if self._extract_tasks:
            await asyncio.gather(*list(self._extract_tasks), return_exceptions=True)
            self._extract_tasks.clear()
        if self._maintain_task is not None:
            self._maintain_task.cancel()
            try:
                await self._maintain_task
            except (asyncio.CancelledError, Exception):
                pass
            self._maintain_task = None
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    async def _check_competing_memory(self) -> None:
        """检查宿主是否还挂着另一套长期记忆系统。

        **两套记忆并行会出三件事**：
        1. 旧的自动写回「人物事实」与「聊天摘要」，新的也抽取事实——
            同一个人的同一件事，两个库各存一份；
        2. 旧的**没有淡化引擎**（段落写进去就赖着不走），
            这正是「总提旧事」的根源；
        3. 模型手里还有旧的检索工具，能从旧库捞回已经作废的事实。

        插件不能改宿主的配置（SDK 只给读接口），
        所以这里**把冲突点出来**并给出退场步骤——
        让人来决定，而不是悄悄改别人的配置。
        """

        probes = (
            ("a_memorix.integration.enable_memory_query_tool", "模型还能检索旧记忆库"),
            ("a_memorix.integration.person_fact_writeback_enabled", "旧系统会自动抽取人物事实"),
            ("a_memorix.integration.chat_summary_writeback_enabled", "旧系统会自动写回聊天摘要"),
            ("a_memorix.integration.enable_person_profile_injection", "旧画像会注入对话"),
            ("a_memorix.integration.heuristic_memory_recall_enabled", "旧系统会「自然拉起」旧记忆"),
        )
        conflicts = []
        for key, why in probes:
            try:
                value = await self.ctx.config.get(key, False)
            except Exception:
                continue
            if value:
                conflicts.append((key, why))
        if not conflicts:
            return
        self.ctx.logger.warning(
            "[memfade] 宿主还有另一套长期记忆系统在跑：%s。"
            "两套并行会互相污染（旧的没有淡化引擎，模型还能从旧库检索）。"
            "退场步骤见插件目录的 tools/retire_legacy_memory.py。",
            "、".join("%s（%s）" % (k, w) for k, w in conflicts),
        )

    async def _maintenance_loop(self) -> None:
        """后台循环：空闲冲刷 + 定期整理。

        机器人一天可能只收到两三条消息，光靠「攒够 N 条再抽」
        永远抽不出来；「说完一段安静下来」正是该总结的时刻。
        """

        try:
            while True:
                await asyncio.sleep(60)
                try:
                    await self._flush_idle_buffers()
                    await self._maintain_all_scopes()
                    self._maintain_ticks += 1
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.ctx.logger.warning("[memfade] 后台维护出错: %s", exc)
        except asyncio.CancelledError:
            return

    async def _maintain_all_scopes(self) -> None:
        """对所有见过的会话跑一遍整理。"""

        engine = self._engine
        if engine is None:
            return
        interval = max(60, int(self.config.fade.maintain_interval_minutes) * 60)
        now = time.time()
        if now - self._last_maintain < interval:
            return
        self._last_maintain = now
        for key in list(self._scopes):
            scope = Scope(platform="qq", chat_type="session", chat_id=key.split(":", 2)[-1])
            try:
                report = await engine.consolidate(scope)
                if report.decayed or report.merged or report.superseded:
                    self.ctx.logger.info("[memfade] 整理完成（%s）: %s", key, report.as_dict())
            except Exception as exc:
                self.ctx.logger.warning("[memfade] 整理失败（%s）: %s", key, exc)

    async def on_config_update(self, scope: str, config_data: dict[str, object], version: str) -> None:
        """配置热重载。"""

        del scope, config_data, version
        self._rebuild_engine()

    def _rebuild_engine(self) -> None:
        """按当前配置重建引擎。"""

        if self._engine is not None:
            self._engine.close()
            self._engine = None
        data_dir = self.ctx.paths.data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        db_name = str(self.config.memory.db_filename or "memfade.db")
        db_path = str(data_dir / db_name)
        config = _build_engine_config(self, db_path)
        llm = None
        if self.config.memory.use_host_llm:
            task_name = str(self.config.memory.llm_task_name or "memory").strip() or "memory"
            llm = HostLLMClient(self, task_name)
        embedder = HostEmbeddingClient(self) if self.config.memory.use_host_embedding else None
        self._engine = MemoryEngine(config, llm=llm, embedder=embedder)
        # 把库里已有的会话补进「已知会话」集合。
        # 不补的话：插件一重启（宿主重启、配置热重载都会重建引擎），
        # 那些没再发过消息的会话就再没人整理了——
        # 档位是读时算的没错，但 **gist 压缩 / 合并 / 淘汰** 都得靠整理任务做。
        try:
            for scope_key, _count in self._engine.store.scope_counts():
                self._scopes.add(str(scope_key))
        except Exception as exc:  # pragma: no cover - 读库失败不该挡住加载
            self.ctx.logger.warning("[memfade] 读取已有会话失败: %s", exc)
        self.ctx.logger.info("[memfade] 引擎就绪：%s", db_path)

    # ------------------------------------------------------------------ #
    # 待抽取消息的落盘
    # ------------------------------------------------------------------ #

    def _buffer_file(self) -> str:
        """缓冲文件路径。"""

        if not self._buffer_path:
            try:
                data_dir = self.ctx.paths.data_dir
                data_dir.mkdir(parents=True, exist_ok=True)
                self._buffer_path = str(data_dir / "memfade_pending.json")
            except Exception:  # pragma: no cover - 没有可写目录就退回内存
                self._buffer_path = ""
        return self._buffer_path

    def _save_buffer(self) -> None:
        """把待抽取的消息写盘。"""

        path = self._buffer_file()
        if not path:
            return
        payload = {
            "buffer": {k: list(v) for k, v in self._buffer.items() if v},
            "at": {k: float(v) for k, v in self._buffer_at.items() if v},
            "saved_at": time.time(),
        }
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception as exc:  # pragma: no cover - 写盘失败不该影响聊天
            self.ctx.logger.warning("[memfade] 待抽取消息落盘失败: %s", exc)

    def _load_buffer(self) -> None:
        """把上次没抽完的消息读回来。"""

        path = self._buffer_file()
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception as exc:
            self.ctx.logger.warning("[memfade] 待抽取消息读取失败: %s", exc)
            return
        buffer = payload.get("buffer") or {}
        at = payload.get("at") or {}
        if not isinstance(buffer, dict):
            return
        restored = 0
        for key, items in buffer.items():
            if not isinstance(items, list) or not items:
                continue
            self._buffer[str(key)] = [m for m in items if isinstance(m, dict)]
            self._buffer_at[str(key)] = float(at.get(key, 0.0) or 0.0)
            restored += len(self._buffer[str(key)])
        try:
            os.remove(path)
        except Exception:
            pass
        if restored:
            self.ctx.logger.info("[memfade] 恢复上次未抽取的消息 %d 条", restored)

    # ------------------------------------------------------------------ #
    # 会话解析
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_message(message: Any) -> Dict[str, Any]:
        """从序列化消息里抽出插件需要的字段。"""

        if not isinstance(message, dict):
            return {}
        info = message.get("message_info")
        info = info if isinstance(info, dict) else {}
        user_info = info.get("user_info")
        user_info = user_info if isinstance(user_info, dict) else {}
        group_info = info.get("group_info")
        group_info = group_info if isinstance(group_info, dict) else {}
        additional = info.get("additional_config")
        additional = additional if isinstance(additional, dict) else {}
        group_id = str(group_info.get("group_id") or "").strip()
        user_id = str(user_info.get("user_id") or "").strip()
        speaker = str(user_info.get("user_cardname") or user_info.get("user_nickname") or "").strip()
        text = str(message.get("processed_plain_text") or "").strip()
        if not text:
            raw_text = message.get("raw_message")
            text = raw_text.strip() if isinstance(raw_text, str) else ""
        session_id = str(message.get("session_id") or "").strip()
        if not session_id:
            for key in ("session_id", "stream_id", "chat_id"):
                value = additional.get(key)
                if value:
                    session_id = str(value).strip()
                    break
        return {
            "platform": str(message.get("platform") or "qq").strip() or "qq",
            "group_id": group_id,
            "user_id": user_id,
            "text": text,
            "own_text": MemFadePlugin._own_text(message),
            "quote_text": MemFadePlugin._quoted_text(message),
            "speaker": speaker,
            "session_id": session_id,
            "chat_type": "group" if group_id else "private",
        }

    @staticmethod
    def _own_text(message: Dict[str, Any]) -> str:
        """只留用户自己说的话：去掉被引用的原文与合并转发。

        **这是记忆库被污染的最大来源。**

        宿主把「被引用的那条消息」拼进用户的正文里（回复别人的话、
        转发一份群公告），用户发出来的其实是「别人的话 + 他自己的话」。
        抽取器对着这份文本做抽取，于是把**机器人自己说过的话**、
        **群公告的原文**当成了用户的话记下来：

        * 主人引用机器人的「你昨晚一口气刷完Re」，于是记忆库里多了一条
          「BotName昨晚一口气刷完了Re」——机器人认领了主人说的话；
        * 主人转发ProgrammingContest群公告求总结，于是「Alice在备赛第18届ProgrammingContest」
          被记了下来——可主人当时明确说过「我没跟你说过我要报名」。

        所以抽取前先把这两块剥掉：**引用与转发不是用户的话。**
        """

        raw = message.get("raw_message")
        parts: List[str] = []
        if isinstance(raw, list):
            for comp in raw:
                if not isinstance(comp, dict):
                    continue
                ctype = str(comp.get("type") or "").strip().lower()
                if ctype != "text":
                    continue
                data = comp.get("data")
                if isinstance(data, str) and data.strip():
                    parts.append(data.strip())
        if parts:
            return " ".join(parts)
        # 拿不到组件（别的宿主实现），退一步：把开头的引用/转发块切掉。
        text = str(message.get("processed_plain_text") or "").strip()
        return MemFadePlugin._strip_leading_blocks(text)

    @staticmethod
    def _quoted_text(message: Dict[str, Any]) -> str:
        """取被引用的那段原文（机器人或别人刚说过的话）。

        **它不是用户的话，但它是上下文。**
        「Master，《影之刃零》买了吗」是机器人问的，
        用户回「买了」——没有这句上下文，抽取器只知道用户「买了」，
        根本不知道买的是什么，最后只能记一句含糊的废话。

        所以：**不删，改成一行标注清楚的上下文**，
        提示词里写死「机器人：的行只用来判断指代，不要从中提取事实」。
        实测（宿主真实 LLM）：
        - 有上下文 → 抽出「Alice已经购买《影之刃零》」（对）；
        - 没上下文 → 这条直接不抽（宁可少记，也不要记含糊的）。
        """

        raw = message.get("raw_message")
        if not isinstance(raw, list):
            return ""
        for comp in raw:
            if not isinstance(comp, dict):
                continue
            if str(comp.get("type") or "").strip().lower() != "reply":
                continue
            data = comp.get("data") or {}
            return str(data.get("target_message_content") or "").strip()
        return ""

    @staticmethod
    def _strip_leading_blocks(text: str) -> str:
        """剥掉开头的引用块（[回复了X的消息: ...]）与转发块（【合并转发消息: ...】）。"""

        out = (text or "").strip()
        for _ in range(8):  # 最多剥几层，防止异常输入把 CPU 拖住
            if out.startswith("【合并转发消息"):
                end = out.rfind("】")
                if end <= 0:
                    break
                out = out[end + 1 :].strip()
                continue
            if out.startswith("[回复了"):
                depth = 0
                end = -1
                for index, char in enumerate(out):
                    if char == "[":
                        depth += 1
                    elif char == "]":
                        depth -= 1
                        if depth == 0:
                            end = index
                            break
                if end <= 0:
                    break
                out = out[end + 1 :].strip()
                continue
            break
        return out

    def _scope_from_kwargs(self, kwargs: Dict[str, Any]) -> Scope:
        """从命令/工具的 kwargs 推作用域。

        命令拿不到完整的 message 结构，但 ``stream_id`` 就是 ``session_id``，
        所以直接用它当作用域键——和注入路径完全一致，不会「命令查不到记忆」。
        """

        parsed = self._parse_message(kwargs.get("message"))
        if parsed.get("session_id"):
            return self._scope_of(parsed)
        stream_id = str(kwargs.get("stream_id") or kwargs.get("session_id") or "").strip()
        return Scope(
            platform=parsed.get("platform") or "qq",
            chat_type="session",
            chat_id=stream_id or "unknown",
            cross_scope=False,
        )

    def _scope_of(self, parsed: Dict[str, Any]) -> Scope:
        """构造作用域。

        用 **session_id** 而不是群号/用户号当作用域键，理由：

        * MaiBot 的 ``session_id = md5(平台+账号+作用域+群号)``——
          **一个群一份、私聊按人一份**，天生就是「会话」粒度；
        * 命令收到的 ``stream_id`` 就是 ``session_id``，
          所以命令与注入用的是同一个作用域键；
        * 它是 md5，重启后不变。

        群号/用户号另存进 ``meta``，方便人工审计时认人。
        """

        chat_id = parsed.get("session_id") or "unknown"
        return Scope(
            platform=parsed.get("platform") or "qq",
            chat_type="session",
            chat_id=str(chat_id),
            cross_scope=False,
        )

    # ------------------------------------------------------------------ #
    # 主链路：注入 + 抽取
    # ------------------------------------------------------------------ #

    @HookHandler(
        "chat.receive.after_process",
        name="memfade_inject_and_extract",
        description="召回相关记忆注入上下文，并按节奏抽取新记忆",
        mode=HookMode.BLOCKING,
        order=HookOrder.EARLY,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_after_process(self, message: Any = None, **kwargs: Any) -> None:
        """入站消息处理完成后：注入记忆 + 记录待抽取的对话。"""

        del kwargs
        if self._engine is None or not self.config.plugin.enabled:
            return None
        parsed = self._parse_message(message)
        if not parsed:
            return None
        text = parsed.get("text") or ""
        scope = self._scope_of(parsed)
        session_id = parsed.get("session_id") or ""
        if session_id and text:
            # 回复器钩子拿不到 items，用这里旁听到的最近一条用户消息做检索词
            self._recent_user_text[session_id] = text
        self._scopes.add(scope.key())

        # 1) 收集对话，达到节奏就抽取
        if self.config.memory.extract_enabled and text:
            if self.config.plugin.verbose:
                self.ctx.logger.info(
                    "[memfade] 旁听消息 scope=%s 第 %d 条", key, self._counter.get(key, 0) + 1
                )
            self._maybe_extract(parsed, scope)

        # 2) 整理交给后台循环（_maintenance_loop），这里不再重复触发
        return None

    @HookHandler(
        "maisaka.planner.before_request",
        name="memfade_inject_planner",
        description="把记忆注入规划请求的上下文",
        mode=HookMode.BLOCKING,
        order=HookOrder.NORMAL,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_planner_before_request(
        self, **kwargs: Any
    ) -> Optional[Dict[str, Any]]:
        """规划器发起模型请求前注入记忆。"""

        return await self._inject_into_items(kwargs)

    @HookHandler(
        "maisaka.replyer.before_request",
        name="memfade_inject_replyer",
        description="把记忆注入回复器的额外提示词",
        mode=HookMode.BLOCKING,
        order=HookOrder.NORMAL,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_replyer_before_request(self, **kwargs: Any) -> Optional[Dict[str, Any]]:
        """回复器发起模型请求前注入记忆。

        这里走 ``extra_prompt`` 而不是改 Context Items：
        它是宿主为插件预留的「追加一段提示词」通道，
        不用序列化/反序列化 item，格式出错的风险小得多
        （群管理插件在生产里也是这么用的）。
        """

        return await self._inject_into_extra_prompt(kwargs)

    async def _inject_into_extra_prompt(self, kwargs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """把记忆追加到本次回复的 extra_prompt。"""

        engine = self._engine
        if engine is None or not self.config.plugin.enabled:
            return None
        if not self.config.memory.inject_enabled:
            return None
        session_id = str(kwargs.get("session_id") or "")
        # 优先用宿主给的「为什么回复」当检索词；没有就用旁听到的最近一条用户消息
        query = str(kwargs.get("reply_reason") or "").strip()
        if not query:
            query = self._recent_user_text.get(session_id, "")
        if not query:
            return None
        scope = Scope(platform="qq", chat_type="session", chat_id=session_id or "unknown")
        try:
            vector = None
            if self.config.memory.use_host_embedding:
                vector = await engine.embed_query(query)
            profile = (
                await engine.aprofile(
                    scope,
                    max_items=max(0, int(self.config.memory.profile_items)),
                    max_chars=max(0, int(self.config.memory.profile_chars)),
                )
                if self._should_inject_profile(query)
                else None
            )
            context = await engine.abuild_context(
                query,
                scope,
                query_vector=vector,
                header=self.config.memory.inject_header or "记忆",
                exclude_ids=profile.ids if profile is not None else (),
                reinforce=False,
            )
            body = self._wrap_context(context.text, profile.text if profile is not None else "")
            if not body:
                return None
            modified = dict(kwargs)
            base = str(modified.get("extra_prompt") or "").strip()
            modified["extra_prompt"] = (base + "\n\n" + body).strip() if base else body
            if context.hits:
                engine.reinforce([hit.memory.id for hit in context.hits])
            return {"success": True, "action": "continue", "modified_kwargs": modified}
        except Exception as exc:
            self.ctx.logger.warning("[memfade] 注入回复提示失败: %s", exc)
            return None

    async def _inject_into_items(
        self, kwargs: Dict[str, Any], *, reinforce: bool = True
    ) -> Optional[Dict[str, Any]]:
        """把召回的记忆写进 Context Items。

        为什么用 ``maisaka.*.before_request`` 而不是 ``chat.receive.after_process``：

        * ``after_process`` 跑在**会话创建之前**（宿主顺序是
          after_process hook → register_message → get_or_create_session），
          那时 ``maisaka.context.append`` 会因为找不到聊天流而抛异常；
        * 这里跑在会话创建之后、模型请求之前，``session_id`` 直接就在载荷里，
          正好是记忆的作用域键；
        * 而且能**直接改写真正发给模型的 Context Items**，
          不会像「往历史里追加」那样被上下文裁剪顺手丢掉。

        ⚠ ``reinforce=False``：**读上下文也是写**。
        注入会强化被注入的记忆（残留学习：强度回升、锚点重置、
        被想起次数 +1）。而 ``recall_count`` 还参与稳定性的间隔重复成长，
        诊断动作（面板自检）如果走默认路径，就把记忆的寿命拉长了好几倍——
        **诊断绝不能改库**。
        """

        engine = self._engine
        if engine is None or not self.config.plugin.enabled:
            return None
        if not self.config.memory.inject_enabled:
            return None
        items = kwargs.get("items")
        if not isinstance(items, list) or not items:
            return None
        session_id = str(kwargs.get("session_id") or "")
        query = self._last_user_text(items)
        if not query:
            return None
        scope = Scope(platform="qq", chat_type="session", chat_id=str(session_id or "unknown"))
        try:
            vector = None
            if self.config.memory.use_host_embedding:
                vector = await engine.embed_query(query)
            profile = (
                await engine.aprofile(
                    scope,
                    max_items=max(0, int(self.config.memory.profile_items)),
                    max_chars=max(0, int(self.config.memory.profile_chars)),
                )
                if self._should_inject_profile(query)
                else None
            )
            context = await engine.abuild_context(
                query,
                scope,
                query_vector=vector,
                header=self.config.memory.inject_header or "记忆",
                # 画像里已经写过的，别在记忆块里再写一遍
                exclude_ids=profile.ids if profile is not None else (),
                # 强化只做一次（build_context 内部也会强化，靠冷却期兜着，
                # 但「读上下文也是写」这件事得在一个地方说清楚）
                reinforce=False,
            )
            body = self._wrap_context(context.text, profile.text if profile is not None else "")
            if not body:
                return None
            new_items = list(items)
            new_items.insert(self._insert_index(items), self._build_memory_item(items, body))
            if reinforce and context.hits:
                engine.reinforce([hit.memory.id for hit in context.hits])
            # ⚠ 必须**整体复制**原始 kwargs 再替换 items：
            # 宿主用 modified_kwargs 整体替换载荷，漏掉 item_schema_version
            # 会被判成「items 无效，已忽略」——记忆看着进去了，其实没进。
            modified = dict(kwargs)
            modified["items"] = new_items
            if self.config.plugin.verbose:
                self.ctx.logger.info(
                    "[memfade] 注入 %d 条记忆（事实 %d / 回声 %d）到 %d 个 item 中",
                    len(context.hits),
                    len(context.facts),
                    len(context.echoes),
                    len(new_items),
                )
            return {"success": True, "action": "continue", "modified_kwargs": modified}
        except Exception as exc:
            self.ctx.logger.warning("[memfade] 注入记忆失败: %s", exc)
            return None

    @staticmethod
    def _last_user_text(items: list) -> str:
        """从 Context Items 里取最后一条真实聊天消息。

        Planner 请求末尾还会混入“时间：…”“你需要输出对BotName发言的分析”
        这类 UserMessageItem。它们不是聊天内容，拿去做向量检索会稳定召回到
        一组与当前话题无关的旧记忆。因此只认 ``<message>`` 和主动任务块，
        其余宿主注入文本一律跳过。
        """

        for item in reversed(items):
            if not isinstance(item, dict) or item.get("item_type") != "UserMessageItem":
                continue
            parts = item.get("parts")
            if not isinstance(parts, list):
                continue
            chunks = []
            for part in parts:
                if isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        chunks.append(text.strip())
            if chunks:
                query = MemFadePlugin._extract_memory_query("\n".join(chunks))
                if query:
                    return query
        return ""

    @staticmethod
    def _extract_memory_query(text: str) -> str:
        """从一条 Context Item 文本中提取真正可检索的聊天内容。"""

        normalized = (text or "").strip()
        if not normalized:
            return ""

        # 宿主序列化聊天项时通常只写开标签（没有 </message>），这里两种都兼容。
        message_opens = list(re.finditer(r"<message\b[^>]*>", normalized, flags=re.IGNORECASE))
        if message_opens:
            body = normalized[message_opens[-1].end() :]
            closing_index = body.rfind("</message>")
            if closing_index >= 0:
                body = body[:closing_index]
            return body.strip()

        proactive_matches = list(
            re.finditer(
                r"<plugin_proactive_task\b[^>]*>(.*?)</plugin_proactive_task>",
                normalized,
                flags=re.IGNORECASE | re.DOTALL,
            )
        )
        if proactive_matches:
            lines = []
            for line in proactive_matches[-1].group(1).splitlines():
                stripped = line.strip()
                if stripped.startswith(("插件请求你主动处理一轮聊天：", "触发原因：", "附加信息：")):
                    lines.append(stripped)
            return "\n".join(lines)

        # 单元测试和部分兼容调用会直接放裸文本；生产里的宿主控制消息则跳过。
        ignored_prefixes = (
            "[系统",
            "[上下文恢复]",
            "[事件-",
            "<system-reminder",
            "<subagent_result",
            "时间：",
            "你需要输出",
            "这是启动时恢复的历史上下文提醒",
        )
        if normalized.startswith(ignored_prefixes):
            return ""
        return normalized

    def _should_inject_profile(self, query: str) -> bool:
        """画像只在问题明显涉及旧事、关系或称呼时注入。"""

        mode = str(self.config.memory.profile_mode or "relevant").strip().lower()
        if mode == "off":
            return False
        if mode == "always":
            return True
        if len(query.strip()) < 2:
            return False
        return bool(
            re.search(
                r"记得|还记得|以前|之前|上次|那次|曾经|说过|提过|约定|答应|"
                r"欠我|欠你|生日|叫我|称呼|关于我|对我的印象|了解我",
                query,
            )
        )

    @staticmethod
    def _insert_index(items: list) -> int:
        """记忆块插在最后一条用户消息之前——它是背景，不是用户刚说的话。"""

        for index in range(len(items) - 1, -1, -1):
            item = items[index]
            if isinstance(item, dict) and item.get("item_type") == "UserMessageItem":
                return index
        return len(items)

    @staticmethod
    def _build_memory_item(items: list, body: str) -> Dict[str, Any]:
        """构造一条合法的 UserMessageItem 快照。

        格式由宿主的 ``serialize_context_item_snapshot`` 定义：
        ``item_type`` / ``meta``（item_id、logical_turn_id、timestamp）/ ``parts``。
        ``logical_turn_id`` 沿用最后一条用户消息的，
        这样它属于当前这一轮，不会破坏工具调用锚点校验。
        """

        logical_turn_id = None
        for item in reversed(items):
            if not isinstance(item, dict) or item.get("item_type") != "UserMessageItem":
                continue
            meta = item.get("meta")
            if isinstance(meta, dict):
                logical_turn_id = meta.get("logical_turn_id")
            break
        return {
            "item_type": "UserMessageItem",
            "meta": {
                "item_id": f"memfade-{uuid.uuid4().hex[:16]}",
                "logical_turn_id": logical_turn_id,
                "timestamp": datetime.now().isoformat(),
            },
            "parts": [{"type": "text", "text": body}],
        }

    @staticmethod
    def _wrap_context(text: str, profile: str = "") -> str:
        """给记忆块加系统前缀。

        不加前缀的话，模型会把这段当成「用户刚说的话」，
        从而做出「用户刚刚告诉了我这件事」这类错误反应。
        """

        blocks = []
        if profile:
            blocks.append(
                "[系统·关于对方] 下面是你对这位用户的长期印象，"
                "属于你已经知道的信息，不要重复确认：\n" + profile
            )
        if text:
            blocks.append(
            "[系统·长期记忆] 以下是你自己长期记住的内容，属于背景信息，"
            "不需要主动提起；只有对方问到或话题正好相关时才自然带出来：\n\n"
                f"{text}"
            )
        return "\n\n".join(blocks)

    def _maybe_extract(self, parsed: Dict[str, Any], scope: Scope) -> None:
        """按节奏抽取记忆（**不阻塞**回复）。

        抽取要问一次 LLM，实测 MiniMax 这类开 thinking 的模型要 30~60 秒。
        它挂在 ``chat.receive.after_process`` 这个阻塞钩子上，
        等于**每 3 条消息就让主人多等一分钟**——
        所以这里只把消息攒好，真正的抽取丢到后台任务里跑。
        """

        engine = self._engine
        if engine is None:
            return
        key = scope.key()
        buffer = self._buffer.setdefault(key, [])
        # 缓冲区里放两种行：
        # - **用户自己说的话**（引用与转发已剥掉），带说话人昵称；
        # - **被引用的原文**（机器人刚说过的话），标成「机器人」行。
        #   它不是用户的话，只是上下文——没有它，抽取器只知道用户「买了」，
        #   不知道买的是什么，只能记一句含糊的废话。
        quote = parsed.get("quote_text") or ""
        if quote and self.config.memory.strip_quotes:
            buffer.append({"role": "assistant", "content": quote})
        content = parsed.get("text") or ""
        if self.config.memory.strip_quotes:
            content = parsed.get("own_text") or content
        entry = {"role": "user", "content": content}
        speaker = parsed.get("speaker") or ""
        if speaker:
            entry["speaker"] = speaker
        buffer.append(entry)
        self._buffer_at[key] = time.time()
        self._save_buffer()
        count = self._counter.get(key, 0) + 1
        self._counter[key] = count
        every = max(1, int(self.config.memory.extract_every_n))
        min_messages = max(1, int(self.config.memory.extract_min_messages))
        if count % every != 0 or len(buffer) < min_messages:
            return
        pending = list(buffer)
        buffer.clear()
        self._save_buffer()
        meta = {
            "group_id": parsed.get("group_id") or "",
            "user_id": parsed.get("user_id") or "",
            "chat_type": parsed.get("chat_type") or "",
        }
        task = asyncio.create_task(self._extract_pending(pending, scope, key, meta))
        self._extract_tasks.add(task)
        task.add_done_callback(self._extract_tasks.discard)

    async def _extract_pending(
        self,
        pending: List[Dict[str, Any]],
        scope: Scope,
        key: str,
        meta: Dict[str, Any],
    ) -> None:
        """后台跑一次抽取。"""

        engine = self._engine
        if engine is None:
            return
        try:
            written = await engine.remember_from_messages(pending, scope, source=key, meta=meta)
            if written:
                self.ctx.logger.info("[memfade] 抽取到 %d 条新记忆（%s）", len(written), key)
            for content, reason in getattr(engine, "last_dropped", []) or []:
                self.ctx.logger.info(
                    "[memfade] 丢弃候选（%s）：%s", reason, (content or "")[:40]
                )
        except Exception as exc:
            self.ctx.logger.warning("[memfade] 抽取记忆失败: %s", exc)
            # 抽取失败不丢内容，放回缓冲区下次一起试
            buffer = self._buffer.setdefault(key, [])
            buffer.extend(pending)
            self._save_buffer()

    async def _drain_extractions(self) -> None:
        """等后台抽取任务跑完（测试与卸载时用）。"""

        while self._extract_tasks:
            await asyncio.gather(*list(self._extract_tasks), return_exceptions=True)

    async def _flush_idle_buffers(self) -> None:
        """把「安静下来」的会话攒下的消息抽成记忆。

        为什么需要这个：机器人一天可能只收到两三条消息，
        而 ``extract_every_n`` 是 3——那点消息永远攒不到阈值，
        记忆就一直是空的。真实对话里「说完一段安静下来」
        正是该总结的时刻。
        """

        engine = self._engine
        if engine is None or not self.config.memory.extract_enabled:
            return
        idle_seconds = max(0, int(self.config.memory.flush_idle_minutes)) * 60
        if idle_seconds <= 0:
            return
        now = time.time()
        for key in list(self._buffer.keys()):
            last = self._buffer_at.get(key, 0.0)
            if not last or now - last < idle_seconds:
                continue
            pending = list(self._buffer.get(key) or [])
            if not pending:
                continue
            self._buffer[key] = []
            self._buffer_at.pop(key, None)
            self._counter.pop(key, None)
            scope = Scope(platform="qq", chat_type="session", chat_id=key.split(":", 2)[-1])
            try:
                written = await engine.remember_from_messages(pending, scope, source=key)
                if written:
                    self.ctx.logger.info(
                        "[memfade] 空闲冲刷抽取到 %d 条新记忆（%s）", len(written), key
                    )
            except Exception as exc:
                self.ctx.logger.warning("[memfade] 空闲冲刷失败: %s", exc)
                self._buffer[key] = pending
                self._buffer_at[key] = now
        self._save_buffer()

    async def _maybe_maintain(self, scope: Scope) -> None:
        """整理单个会话（带节流）。后台循环用的是 _maintain_all_scopes。"""

        engine = self._engine
        if engine is None:
            return
        interval = max(60, int(self.config.fade.maintain_interval_minutes) * 60)
        now = time.time()
        if now - self._last_maintain < interval:
            return
        self._last_maintain = now
        try:
            report = await engine.consolidate(scope)
            self.ctx.logger.info("[memfade] 整理完成: %s", report.as_dict())
        except Exception as exc:
            self.ctx.logger.warning("[memfade] 整理失败: %s", exc)

    # ------------------------------------------------------------------ #
    # 命令
    # ------------------------------------------------------------------ #

    @Command(
        "记忆",
        description="查看记忆。/记忆 查当前会话记住的东西，/记忆 搜 <关键词>，"
        "/记忆 整理 立刻跑一轮整理，/记忆 置顶 <内容> 让它永不淡化，"
        "/记忆 修正 <老内容> => <新内容> 改掉记错的那条，"
        "/记忆 接管 看看记忆板块归谁管，/记忆 清空 确认 清空这个会话的记忆",
        pattern=r"^/(?:记忆|memory)(?:\s+(?P<action>搜|search|整理|maintain|置顶|pin|取消置顶|unpin|修正|fix|改|接管|takeover|体检|check|清空|clear|wipe)?)?"
        r"(?:\s+(?P<query>.+))?$",
    )
    async def cmd_memory(self, **kwargs: Any) -> tuple:
        """记忆查询命令。"""

        return await handle_cmd_memory(self, **kwargs)

    @Command(
        "记住",
        description="显式记住一件事。/记住 <内容>",
        pattern=r"^/(?:记住|remember)\s+(?P<content>.+)$",
    )
    async def cmd_remember(self, **kwargs: Any) -> tuple:
        """显式记住。"""

        return await handle_cmd_remember(self, _self_names(self), **kwargs)

    @Command(
        "忘掉",
        description="忘掉一条记忆。/忘掉 <记忆内容片段>",
        pattern=r"^/(?:忘掉|忘记|forget)\s+(?P<content>.+)$",
    )
    async def cmd_forget(self, **kwargs: Any) -> tuple:
        """忘掉一条记忆。"""

        return await handle_cmd_forget(self, **kwargs)

    # ------------------------------------------------------------------ #
    # 工具：让机器人自己决定要不要记
    # ------------------------------------------------------------------ #

    @Tool(
        "remember_something",
        description="把一件值得长期记住的事写进记忆库。用户明确表示希望被记住、"
        "承诺、约定、生日、偏好等适合长期保留的信息使用。"
        "一次只记一件事，写成一句话（30 字以内）；"
        "同时给出「谁-怎么样-什么」三段，记忆系统靠它发现互相矛盾的事实。",
        # ⚠ 必须显式声明 visibility：
        # 宿主给插件工具的默认可见性是 **deferred**——
        # 不进 planner 的工具清单，模型得先调 tool_search() 才发现得了。
        # 「她自然会想到用这个工具」是不靠谱的。
        # 规则见本机完整版 L5.2（「插件 Tool 默认是延迟发现的」）。
        visibility="visible",
        parameters={
            "content": {"type": "string", "description": "要记住的内容，一句话，30 字以内", "required": True},
            "subject": {"type": "string", "description": "谁（例：BotName）"},
            "predicate": {"type": "string", "description": "怎么样（例：住在 / 喜欢 / 参加）"},
            "object": {"type": "string", "description": "什么（例：上海 / 辣的食物 / 第18届ProgrammingContest）"},
            "kind": {
                "type": "string",
                "description": "类型：semantic 事实 / preference 喜好 / episodic 事件 / relation 关系",
                "required": False,
            },
        },
    )
    async def tool_remember(self, content: str = "", kind: str = "semantic", **kwargs: Any) -> Dict[str, Any]:
        """让模型自己写入一条记忆。"""

        message = kwargs.get("message")
        subject = str(kwargs.get("subject") or "").strip()
        predicate = str(kwargs.get("predicate") or "").strip()
        object_value = str(kwargs.get("object") or "").strip()
        engine = self._engine
        text = (content or "").strip()
        if engine is None or not text:
            return {"name": "remember_something", "content": "没记下来：内容为空"}
        scope = self._scope_from_kwargs(kwargs)
        memory_kind = {
            "semantic": MemoryKind.SEMANTIC,
            "preference": MemoryKind.PREFERENCE,
            "episodic": MemoryKind.EPISODIC,
            "relation": MemoryKind.RELATION,
        }.get(str(kind or "").lower(), MemoryKind.SEMANTIC)
        draft = MemoryDraft(
            content=text,
            kind=memory_kind,
            importance=0.8,
            subject=subject,
            predicate=predicate,
            object=object_value,
            cross_scope=bool(self.config.memory.cross_session),
            source="tool",
        )
        # ⚠ **工具路径也必须过闸门**。
        # 抽取那一整套纪律（主语纪律 + 时效/过度概括/临时状态）只管 LLM 抽取，
        # 模型自己调「记住」工具时是**另一条路**——不拦的话，
        # 一句游戏数据就能被当成「关于某个人的稳定事实」记进去
        # （实测漏过一条：主语还是群里另一个人）。
        verdict = check_remember_request(
            draft,
            focus_subjects=self.config.memory.focus_subjects,
            self_names=_self_names(self),
        )
        if verdict.action == "drop":
            return {
                "name": "remember_something",
                "content": "没记下来：%s（这条不值得长期记住）" % verdict.reason,
            }
        if verdict.action == "downgrade":
            draft.kind = MemoryKind.EPISODIC
        # 依据原话：模型是在这轮对话里决定要记的，把用户那句话留下来，
        # 事后能看出「这条是从哪句话来的」。
        quote = str(self._parse_message(kwargs.get("message")).get("text") or "").strip()
        if quote:
            draft.meta = {**dict(draft.meta or {}), "quote": quote[:120]}
        written = engine.remember_atomic(draft, scope)
        if not written:
            return {"name": "remember_something", "content": "没记下来（内容不重要或与已有记忆重复）"}
        await engine.embed_memories(written)
        if len(written) == 1:
            return {"name": "remember_something", "content": f"记住了：{written[0].content}"}
        return {
            "name": "remember_something",
            "content": "记住了这 %d 件事：%s"
            % (len(written), "；".join(m.content for m in written)),
        }

    @Tool(
        "recall_memories",
        description="检索长期记忆：当对方问起「我以前说过什么」「还记得吗」"
        "「之前那件事」这类需要翻旧账的问题时用。"
        "记忆库会自动注入相关记忆，这个工具用来**主动深挖**"
        "（比如对方明确要看全部相关记录）。",
        # ⚠ 必须显式声明 visibility：宿主给插件工具的默认可见性是 **deferred**，
        # 不进 planner 的工具清单，模型得先调 tool_search() 才发现得了。
        visibility="visible",
        parameters={
            "query": {"type": "string", "description": "要查什么（关键词或一句话）", "required": True},
            "limit": {"type": "integer", "description": "最多返回几条（默认 5）", "required": False},
        },
    )
    async def tool_recall(self, query: str = "", limit: int = 5, **kwargs: Any) -> Dict[str, Any]:
        """让模型主动检索长期记忆（替代宿主旧记忆系统的「检索长期记忆」工具）。"""

        engine = self._engine
        text = (query or "").strip()
        if engine is None or not text:
            return {"name": "recall_memories", "content": "没查到：检索词是空的"}
        scope = self._scope_from_kwargs(kwargs)
        top_k = max(1, min(10, int(limit or 5)))
        try:
            vector = await engine.embed_query(text)
        except Exception:
            vector = None
        # ⚠ require_match=True：显式检索必须真的命中，
        # 不把「最近写入」但跟问题无关的记忆混进来。
        hits = await engine.arecall(text, scope, top_k=top_k, query_vector=vector, require_match=True)
        if not hits:
            return {"name": "recall_memories", "content": "记忆库里没有相关的记录。"}
        lines = []
        for hit in hits:
            marker = "（可能已经变了）" if hit.tier == "echo" else ""
            lines.append("· %s%s" % (hit.memory.content, marker))
        return {
            "name": "recall_memories",
            "content": "查到 %d 条：\n%s" % (len(hits), "\n".join(lines)),
        }

    # ------------------------------------------------------------------ #
    # WebUI / API
    # ------------------------------------------------------------------ #

    @API("memfade_stats", description="读取记忆引擎的状态统计", version="1")
    async def memfade_stats(self) -> Dict[str, Any]:
        return await api_stats(self)

    @API("memfade_overview", description="记忆引擎总览：各淡化档位分布与最近记忆", version="1")
    async def memfade_overview(self, limit: int = 20) -> Dict[str, Any]:
        return await api_overview(self, limit=limit)

    @API("memfade_do_search", description="在记忆库里检索（WebUI 动作）", version="1")
    async def memfade_do_search(self, query: str = "", limit: int = 10) -> Dict[str, Any]:
        return await api_do_search(self, query=query, limit=limit)

    @API("memfade_search_result", description="读取上一次检索的结果", version="1")
    async def memfade_search_result(self) -> Dict[str, Any]:
        return {"results": getattr(self, "_last_search", [])}

    @API("memfade_search", description="按关键词检索记忆", version="1")
    async def memfade_search(self, query: str = "", limit: int = 8) -> Dict[str, Any]:
        return await api_search(self, query=query, limit=limit)

    @API("memfade_consolidate", description="立刻跑一轮记忆整理", version="1")
    async def memfade_consolidate(self) -> Dict[str, Any]:
        return await api_consolidate(self)

    @API("memfade_selfcheck", description="自检：跑一遍注入流程并返回将要写入的 item", version="1")
    async def memfade_selfcheck(self, query: str = "今天吃什么") -> Dict[str, Any]:
        return await api_selfcheck(self, query=query)

    @API("memfade_extract_check", description="自检：用一段示例对话跑一遍 LLM 抽取", version="1")
    async def memfade_extract_check(self, conversation: str = "") -> Dict[str, Any]:
        return await api_extract_check(self, conversation=conversation)

    @API("memfade_curve", description="读取淡化曲线（各记忆种类的保留率）", version="1")
    async def memfade_curve(self, days: int = 60) -> Dict[str, Any]:
        return await api_curve(days=days)

    @API("memfade_canonicalize", description="把零散事实规范化成「一件事一条」", version="1")
    async def memfade_canonicalize(self, facts: Any = None) -> Dict[str, Any]:
        return await api_canonicalize(self, facts=facts)

    @API("memfade_why", description="解释「为什么召回了这些记忆」", version="1")
    async def memfade_why(self, query: str = "", limit: int = 6, session_id: str = "") -> Dict[str, Any]:
        return await api_why(self, query=query, limit=limit, session_id=session_id)

    @API("memfade_why_result", description="读取上一次「为什么召回」的结果", version="1")
    async def memfade_why_result(self) -> Dict[str, Any]:
        return {"results": getattr(self, "_last_explain", [])}

    @API("memfade_quality", description="记忆库体检：长度、分句、三元组覆盖、重复", version="1")
    async def memfade_quality(self) -> Dict[str, Any]:
        return await api_quality(self)

    @API("memfade_export", description="导出记忆（JSON）", version="1")
    async def memfade_export(self, limit: int = 5000) -> Dict[str, Any]:
        return await api_export(self, limit=limit)

    @API("memfade_clear_scope", description="清空当前会话的记忆（不可逆）", version="1")
    async def memfade_clear_scope(self) -> Dict[str, Any]:
        return await api_clear_scope(self)

    @API("memfade_import", description="导入记忆（JSON：导出文件 / 别的机器的库）", version="1")
    async def memfade_import(self, payload: str = "", scope_id: str = "") -> Dict[str, Any]:
        return await api_import(self, payload=payload, scope_id=scope_id)

    @API("memfade_edit_memory", description="改掉记错的那条记忆（内容 / 依据原话）", version="1")
    async def memfade_edit_memory(
        self, memory_id: str = "", content: str = "", quote: str = ""
    ) -> Dict[str, Any]:
        return await api_edit_memory(self, memory_id=memory_id, content=content, quote=quote)

    @API("memfade_delete_memory", description="删掉一条记错的记忆", version="1")
    async def memfade_delete_memory(self, memory_id: str = "") -> Dict[str, Any]:
        return await api_delete_memory(self, memory_id=memory_id)

    def _busiest_scope_id(self, engine) -> str:
        return busiest_scope_id(engine)

    async def _canonicalize_chunked(
        self, engine, items: List[str], depth: int = 0
    ) -> List[Dict[str, Any]]:
        return await canonicalize_chunked(self, engine, items, depth=depth)

def create_plugin() -> MemFadePlugin:
    """创建插件实例。"""

    return MemFadePlugin()






