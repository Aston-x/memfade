"""MaiBot 宿主 LLM 与嵌入客户端适配器。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Sequence

if TYPE_CHECKING:
    from plugin import MemFadePlugin


class HostLLMClient:
    """把宿主的 LLM 能力包装成 memfade 的 LLM 协议。"""

    def __init__(self, plugin: "MemFadePlugin", task_name: str = "memory") -> None:
        self._plugin = plugin
        self._task_name = task_name

    async def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str:
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        result = await self._plugin.ctx.llm.generate(
            messages,
            task_name=self._task_name,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
        )
        if not isinstance(result, dict):
            return ""
        if not result.get("success", True):
            raise RuntimeError(str(result.get("error") or "宿主 LLM 调用失败"))
        return str(result.get("response") or "")


class HostEmbeddingClient:
    """把宿主的嵌入能力包装成 memfade 的 Embedding 协议。"""

    def __init__(self, plugin: "MemFadePlugin", model: str = "host:embedding") -> None:
        self._plugin = plugin
        self.model = model

    async def embed(self, texts: Sequence[str]) -> List[List[float]]:
        items = list(texts)
        if not items:
            return []
        result = await self._plugin.ctx.llm.embed(texts=items, task_name="embedding")
        if not isinstance(result, dict) or not result.get("success", False):
            return [[] for _ in items]
        out: List[List[float]] = []
        for entry in result.get("results") or []:
            vector = entry.get("embedding") if isinstance(entry, dict) else None
            out.append([float(v) for v in (vector or [])])
        while len(out) < len(items):
            out.append([])
        return out[: len(items)]
