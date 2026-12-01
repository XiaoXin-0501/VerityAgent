"""图扩展接口：seed 实体 → 1 跳强关系 → next-hop 实体 / 证据 chunk。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from rag.shared.models import GraphExpansionPolicy

__all__ = ["GraphChunkRef", "GraphExpander", "GraphChunkExpander"]


@dataclass(frozen=True, slots=True)
class GraphChunkRef:
    """图证据 chunk 引用；不含正文，由 Retriever 到向量库批量补水。"""

    chunk_id: str
    doc_id: str
    next_hop_name: str
    relation: str
    evidence_count: int = 0
    seed_name: str | None = None
    next_hop_kb_id: str | None = None


class GraphExpander(Protocol):
    """图扩展协议：seed 实体 → 1 跳强关系 → next-hop 实体。"""

    async def expand(
        self,
        *,
        seed_entities: list[str],
        kb_ids: list[str],
        policy: GraphExpansionPolicy,
    ) -> list[str]:
        """返回下一跳实体名；图不可用时返回空列表，不抛穿。"""
        ...


class GraphChunkExpander(Protocol):
    """图证据 chunk 扩展协议（v2）。

    与 ``GraphExpander`` 的区别：直接返回关系证据 chunk_id/doc_id，不再让
    Retriever 把 next-hop 实体名重新做 BM25/向量召回；正文由 Retriever 按
    chunk_id 批量补水。
    """

    async def expand_chunks(
        self,
        *,
        seed_entities: list[str],
        kb_ids: list[str],
        policy: GraphExpansionPolicy,
        trace_id: str | None = None,
    ) -> list[GraphChunkRef]:
        """返回 next-hop 关系的证据 chunk；图不可用时返回空列表。"""
        ...
