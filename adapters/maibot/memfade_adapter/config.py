"""MaiBot 适配器配置模型与引擎配置转换。"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, List

from maibot_sdk import Field, PluginConfigBase
from memfade import MemFadeConfig

if TYPE_CHECKING:
    from plugin import MemFadePlugin


class PluginSectionConfig(PluginConfigBase):
    """插件基础配置。"""

    __ui_label__ = "插件"
    __ui_icon__ = "package"
    __ui_order__ = 0

    enabled: bool = Field(default=False, description="是否启用记忆插件")
    config_version: str = Field(default="2.0.0", description="配置版本")
    verbose: bool = Field(default=False, description="是否输出详细日志")


class MemorySectionConfig(PluginConfigBase):
    """记忆行为配置。"""

    __ui_label__ = "记忆"
    __ui_icon__ = "brain"
    __ui_order__ = 1

    inject_enabled: bool = Field(default=True, description="是否把记忆注入对话上下文")
    inject_header: str = Field(default="记忆", description="注入块的小标题")
    max_inject_tokens: int = Field(default=600, description="注入上下文的 token 预算")
    top_k: int = Field(default=8, description="每轮最多召回几条记忆")
    echo_max: int = Field(default=3, description="最多注入几条已淡出的旧记忆")
    profile_mode: str = Field(
        default="relevant",
        description="「关于对方」画像注入模式：relevant=只在问到旧事/关系线索时，always=每轮常驻，off=关闭",
    )
    profile_items: int = Field(default=6, description="「关于对方」画像最多几条")
    profile_chars: int = Field(default=300, description="画像块字数上限")

    extract_enabled: bool = Field(default=True, description="是否从对话中抽取记忆")
    extract_every_n: int = Field(default=3, description="每隔多少轮抽取一次")
    flush_idle_minutes: int = Field(default=10, description="会话安静多久后把攒下的消息抽成记忆")
    extract_min_messages: int = Field(default=2, description="一轮里至少几条消息才抽取")
    min_importance: float = Field(
        default=0.45,
        description="低于此显著性的内容不入库（稳定事实的门槛；事件类另有低门槛）",
    )
    store_evidence: bool = Field(
        default=True,
        description="给每条记忆存「依据原话」：面板上能看见它是从哪句话来的，"
        "写入前的闸门也靠它核对「记忆里的断言是不是模型自己加的」",
    )

    self_names: list[str] = Field(
        default_factory=list,
        description="机器人自己的名字：主语是它时不入库（留空则自动读宿主 bot_config 的 nickname）",
    )
    focus_subjects: list[str] = Field(
        default_factory=list,
        description="只记这些主语的事（留空=不限制；群聊里认识很多人时用）",
    )
    subject_hint: str = Field(
        default="",
        description="抽取提示词里的人物提示，形如「（BotName / Alice）」",
    )
    require_person_subject: bool = Field(
        default=True,
        description="主语必须是人（对话里出现过的名字或常见身份称呼），公共知识不入库",
    )
    strip_quotes: bool = Field(
        default=True,
        description="抽取前剥掉被引用的原文与合并转发（污染的最大来源）",
    )

    use_host_llm: bool = Field(default=True, description="抽取与摘要复用宿主 LLM")
    llm_task_name: str = Field(default="memory", description="宿主模型任务名（memory/utils 均可）")
    use_host_embedding: bool = Field(default=True, description="向量检索复用宿主嵌入模型")

    db_filename: str = Field(default="memfade.db", description="记忆数据库文件名")
    cross_session: bool = Field(default=False, description="是否允许跨会话共享（默认关闭）")


class FadeSectionConfig(PluginConfigBase):
    """淡化策略配置。"""

    __ui_label__ = "淡化"
    __ui_icon__ = "trending-down"
    __ui_order__ = 2

    recall_alpha: float = Field(default=0.35, description="被想起时的强度回升幅度")
    weaken_alpha: float = Field(default=0.5, description="被削弱时的强度下降幅度")
    archive_after_days: int = Field(default=0, description="归档多少天后物理删除（0=永不删）")
    maintain_interval_minutes: int = Field(default=60, description="整理任务的间隔（分钟）")
    gist_enabled: bool = Field(default=True, description="淡出时是否压缩成一行摘要")


class MaintenanceSectionConfig(PluginConfigBase):
    """整理与观察归纳配置。"""

    __ui_label__ = "归纳与整理"
    __ui_icon__ = "sparkles"
    __ui_order__ = 3

    enable_reflect: bool = Field(default=True, description="是否启用多条记忆观察归纳（reflect）")
    reflect_min_sources: int = Field(default=3, description="触发归纳所需的最少源记忆条数")
    reflect_max_sources: int = Field(default=10, description="单轮归纳最多读取的源记忆条数")
    reflect_min_active: int = Field(default=5, description="触发归纳所需的活跃记忆阈值")


class MemFadePluginConfig(PluginConfigBase):
    """插件总配置。"""

    plugin: PluginSectionConfig = Field(default_factory=PluginSectionConfig)
    memory: MemorySectionConfig = Field(default_factory=MemorySectionConfig)
    fade: FadeSectionConfig = Field(default_factory=FadeSectionConfig)
    maintenance: MaintenanceSectionConfig = Field(default_factory=MaintenanceSectionConfig)


def host_bot_names(plugin_dir: str) -> List[str]:
    """从宿主配置里读机器人自己的名字（plugin_dir 形如 <MaiBot根>/plugins/<插件名>）。"""

    names: List[str] = []
    try:
        host_root = os.path.dirname(os.path.dirname(plugin_dir))
        config_path = os.path.join(host_root, "config", "bot_config.toml")
        if not os.path.exists(config_path):
            return names
        with open(config_path, "r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped.startswith("nickname"):
                    continue
                _, _, value = stripped.partition("=")
                value = value.split("#", 1)[0].strip().strip('"').strip("'")
                if value:
                    names.append(value)
                break
    except Exception:
        return names
    return names


def self_names(plugin: "MemFadePlugin", plugin_dir: str) -> List[str]:
    """机器人自己的名字：配置里写的优先，否则自动读宿主配置。"""

    configured = [str(n).strip() for n in (plugin.config.memory.self_names or []) if str(n).strip()]
    return configured or host_bot_names(plugin_dir)


def build_engine_config(plugin: "MemFadePlugin", db_path: str, plugin_dir: str) -> MemFadeConfig:
    """把插件配置翻译成核心配置。"""

    cfg = plugin.config
    mem = cfg.memory
    fade = cfg.fade
    maint = getattr(cfg, "maintenance", None) or MaintenanceSectionConfig()
    focus = tuple(str(n).strip() for n in (mem.focus_subjects or []) if str(n).strip())
    data = {
        "storage": {"db_path": db_path, "enable_fts": True, "enable_vector": mem.use_host_embedding},
        "extraction": {
            "enabled": mem.extract_enabled,
            "every_n_turns": max(1, int(mem.extract_every_n)),
            "min_messages": max(1, int(mem.extract_min_messages)),
            "min_importance": float(mem.min_importance),
            "store_evidence": bool(mem.store_evidence),
            "max_per_batch": 8,
            "use_rules_fallback": True,
            "promote_cross_scope": bool(mem.cross_session),
            "subject_hint": str(mem.subject_hint or ""),
            "self_names": tuple(self_names(plugin, plugin_dir)),
            "focus_subjects": tuple(focus),
            "require_person_subject": bool(mem.require_person_subject),
            "strip_quotes": bool(mem.strip_quotes),
        },
        "retrieval": {
            "top_k": max(1, int(mem.top_k)),
            "budget_tokens": max(50, int(mem.max_inject_tokens)),
            "echo_max": max(0, int(mem.echo_max)),
        },
        "fade": {
            "recall_alpha": float(fade.recall_alpha),
            "weaken_alpha": float(fade.weaken_alpha),
            "gist_enabled": bool(fade.gist_enabled),
            "archive_after_days": max(0, int(fade.archive_after_days)),
        },
        "maintenance": {
            "enabled": True,
            "interval_seconds": max(60, int(fade.maintain_interval_minutes) * 60),
            "enable_reflect": bool(maint.enable_reflect),
            "reflect_min_sources": max(2, int(maint.reflect_min_sources)),
            "reflect_max_sources": max(2, int(maint.reflect_max_sources)),
            "reflect_min_active": max(2, int(maint.reflect_min_active)),
        },
    }
    return MemFadeConfig.from_dict(data)
