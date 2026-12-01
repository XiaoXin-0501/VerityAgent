"""Neo4j 图扩展适配器：seed 实体 → 1 跳强关系 → next-hop 实体 / 证据 chunk。

v2 默认使用 ``expand_chunks``：Neo4j 直接返回关系证据 chunk_id
（``next-hop -[:MENTIONED_IN]-> ChunkRef -[:EVIDENCE_FOR]-> Relation``），
Retriever 再按 chunk_id 到 Weaviate 批量补水正文；不再把 next-hop 实体名
重新交给 BM25/向量召回。``expand`` 保留为旧接口/兼容路径。

图不可用时返回空列表并记录 ``last_error``，由 pipeline 转成
GRAPH_FAILED/GRAPH_LOW_EVIDENCE 告警，不中断整次检索。
"""

from __future__ import annotations

import logging
import time
from contextvars import ContextVar
from typing import Any

from rag.shared.events import (
    RagEvent,
    RagEventName,
    RagEventSink,
    emit_rag_event,
)
from rag.shared.models import GraphExpansionPolicy
from store.neo4j import GraphStore

from .graph import GraphChunkRef

__all__ = ["Neo4jGraphExpander"]

logger = logging.getLogger(__name__)


class Neo4jGraphExpander:
    """基于 ``GraphStore.expand_next_hops`` 的检索扩展实现。"""

    def __init__(
        self,
        *,
        graph_store: GraphStore | None = None,
        event_sink: RagEventSink | None = None,
    ) -> None:
        """保存图存储门面与事件接收端；连接在首次查询时惰性建立。"""
        self.store = graph_store or GraphStore()
        self.event_sink = event_sink
        # 精确 seed 未命中时最多解析多少个近似节点；过大会把短词扩成
        # 大量近义节点，反而稀释 next-hop。
        self._seed_fuzzy_limit = 5
        # 最近一次扩展失败原因；用 ContextVar 隔离并发请求，避免 A 请求的
        # 失败被 B 请求读到。pipeline 读取后写 GRAPH_FAILED 告警。
        self._last_error: ContextVar[str | None] = ContextVar(
            "rag_graph_last_error", default=None
        )

    @property
    def last_error(self) -> str | None:
        """当前异步上下文最近一次图扩展失败原因。"""
        return self._last_error.get()

    async def expand(
        self,
        *,
        seed_entities: list[str],
        kb_ids: list[Any],
        policy: GraphExpansionPolicy,
        trace_id: str | None = None,
    ) -> list[str]:
        """返回去重后的下一跳实体；按证据数/种子顺序稳定去重。"""
        self._last_error.set(None)
        if not seed_entities or not kb_ids or not policy.enabled:
            return []
        # v1 只允许 1 跳；max_hops 保留为配置/未来扩展，不在这里静默走多跳。
        if policy.max_hops > 1:
            logger.warning(
                "graph_max_hops=%s，v1 只执行 1 跳",
                policy.max_hops,
            )
        started = time.perf_counter()
        ids = list(dict.fromkeys(str(item) for item in kb_ids))
        # next-hop 先全量收集再按证据数排序截断：规划实体可能同时包含
        # 中文和英文 seed，不能在第一个语言凑满 max_next_hops 后提前结束，
        # 否则另一语言的图节点永远不参与召回。
        evidence: dict[str, int] = {}
        order: dict[str, int] = {}
        seed_kbs: set[str] = set()
        next_hop_kbs: set[str] = set()
        try:
            for seed in seed_entities:
                # 一次查询覆盖全部授权 KB：seed/关系/下一跳都允许来自
                # kb_ids 集合内的任意库，不再按单库串行展开。
                rows = await self.store.expand_next_hops(
                    seed=seed,
                    kb_ids=ids,
                    min_evidence=policy.min_evidence,
                    limit=max(1, policy.max_next_hops),
                    hub_as_intermediate=policy.hub_as_intermediate,
                )
                if not rows:
                    # 规划实体是标准名，图节点可能来自正文原词（如
                    # “犬细小病毒病” vs “细小病毒”）。精确命中为空时才做
                    # 一次近似解析，避免正常路径额外查询；近似命中仍需
                    # 通过同一证据阈值。
                    names = await self.store.resolve_seed_names(
                        seed=seed,
                        kb_ids=ids,
                        limit=self._seed_fuzzy_limit,
                    )
                    matched = [name for name in names if name != seed]
                    if matched:
                        logger.info(
                            "图 seed 未精确命中，使用近似节点: seed=%s matched=%s",
                            seed,
                            matched,
                        )
                    for name in matched:
                        rows.extend(
                            await self.store.expand_next_hops(
                                seed=name,
                                kb_ids=ids,
                                min_evidence=policy.min_evidence,
                                limit=max(1, policy.max_next_hops),
                                hub_as_intermediate=policy.hub_as_intermediate,
                            )
                        )
                for row in rows:
                    name = str(row.get("next_hop_name") or "").strip()
                    if row.get("seed_kb_id"):
                        seed_kbs.add(str(row["seed_kb_id"]))
                    if row.get("next_hop_kb_id"):
                        next_hop_kbs.add(str(row["next_hop_kb_id"]))
                    if not name:
                        continue
                    order.setdefault(name, len(order))
                    score = int(row.get("evidence_count") or 0)
                    evidence[name] = max(evidence.get(name, 0), score)
        except Exception as exc:  # noqa: BLE001 - 图失败必须降级，不抛穿
            self._last_error.set(str(exc))
            logger.warning("Neo4j 图扩展失败: %s", exc)
            await emit_rag_event(
                self.event_sink,
                RagEvent(
                    name=RagEventName.GRAPH_END,
                    payload={"status": "failed", "cause": str(exc)[:300]},
                    trace_id=trace_id,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                ),
            )
            return []
        # 跨 seed 按证据数降序、同分按首次出现顺序，截断到配置上限。
        next_hops = sorted(
            evidence,
            key=lambda name: (-evidence[name], order.get(name, 0)),
        )[: max(1, policy.max_next_hops)]
        duration_ms = int((time.perf_counter() - started) * 1000)
        await emit_rag_event(
            self.event_sink,
            RagEvent(
                name=RagEventName.GRAPH_END,
                payload={
                    "seed_count": len(seed_entities),
                    "kb_count": len(ids),
                    "seed_hit_kb_count": len(seed_kbs),
                    "next_hop_count": len(next_hops),
                    "next_hop_kb_count": len(next_hop_kbs),
                    "duration_ms": duration_ms,
                },
                trace_id=trace_id,
                duration_ms=duration_ms,
            ),
        )
        return next_hops

    async def expand_chunks(
        self,
        *,
        seed_entities: list[str],
        kb_ids: list[Any],
        policy: GraphExpansionPolicy,
        trace_id: str | None = None,
    ) -> list[GraphChunkRef]:
        """返回下一跳关系的证据 chunk（v2）。

        与 ``expand`` 不同：这里不返回实体名给 Retriever 再做 BM25/向量召回，
        而是直接用 Neo4j 中 ``next-hop -> MENTIONED_IN -> ChunkRef`` 且
        ``ChunkRef -> EVIDENCE_FOR -> Relation`` 的证据 chunk_id。正文由
        Retriever 按 id 批量补水。
        """
        self._last_error.set(None)
        if not seed_entities or not kb_ids or not policy.enabled:
            return []
        if policy.max_hops > 1:
            logger.warning(
                "graph_max_hops=%s，v1 只执行 1 跳",
                policy.max_hops,
            )
        started = time.perf_counter()
        ids = list(dict.fromkeys(str(item) for item in kb_ids))
        collected: dict[str, GraphChunkRef] = {}
        next_hop_names: set[str] = set()
        seed_kbs: set[str] = set()
        next_hop_kbs: set[str] = set()

        async def _rows(seed_name: str) -> list[dict[str, Any]]:
            """查一个 seed 的 next-hop 证据 chunk；单 query 覆盖全部授权 KB。"""
            return await self.store.expand_next_hop_chunks(
                seed=seed_name,
                kb_ids=ids,
                min_evidence=policy.min_evidence,
                # 每个 next-hop 可能对应多个证据 chunk；上限按 next-hop 数放大。
                limit=max(20, policy.max_next_hops * 10),
                hub_as_intermediate=policy.hub_as_intermediate,
            )

        try:
            for seed in seed_entities:
                rows = await _rows(seed)
                if not rows:
                    # 与 expand 相同的近似节点兜底：标准名未命中图节点时，
                    # 用包含关系解析图中的正文原词。
                    names = await self.store.resolve_seed_names(
                        seed=seed,
                        kb_ids=ids,
                        limit=self._seed_fuzzy_limit,
                    )
                    matched = [name for name in names if name != seed]
                    if matched:
                        logger.info(
                            "图 seed 未精确命中，使用近似节点: seed=%s matched=%s",
                            seed,
                            matched,
                        )
                    for name in matched:
                        rows.extend(await _rows(name))
                for row in rows:
                    chunk_id = str(row.get("chunk_id") or "").strip()
                    if not chunk_id:
                        continue
                    name = str(row.get("next_hop_name") or "").strip()
                    if name:
                        next_hop_names.add(name)
                    if row.get("seed_kb_id"):
                        seed_kbs.add(str(row["seed_kb_id"]))
                    if row.get("next_hop_kb_id"):
                        next_hop_kbs.add(str(row["next_hop_kb_id"]))
                    evidence = int(row.get("evidence_count") or 0)
                    candidate = GraphChunkRef(
                        chunk_id=chunk_id,
                        doc_id=str(row.get("doc_id") or ""),
                        next_hop_name=name,
                        relation=str(row.get("relation") or ""),
                        evidence_count=evidence,
                        seed_name=str(row.get("seed_name") or seed),
                        next_hop_kb_id=(
                            str(row["next_hop_kb_id"])
                            if row.get("next_hop_kb_id")
                            else None
                        ),
                    )
                    existing = collected.get(chunk_id)
                    if existing is None or evidence > existing.evidence_count:
                        collected[chunk_id] = candidate
        except Exception as exc:  # noqa: BLE001 - 图失败必须降级，不抛穿
            self._last_error.set(str(exc))
            logger.warning("Neo4j 图 chunk 扩展失败: %s", exc)
            await emit_rag_event(
                self.event_sink,
                RagEvent(
                    name=RagEventName.GRAPH_END,
                    payload={"status": "failed", "cause": str(exc)[:300]},
                    trace_id=trace_id,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                ),
            )
            return []

        # 证据数降序；同证据按 next-hop 名/ chunk_id 稳定排序。
        ordered = sorted(
            collected.values(),
            key=lambda item: (
                -item.evidence_count,
                item.next_hop_name,
                item.chunk_id,
            ),
        )
        # 总量安全阀：避免一个 hub seed 把几百个证据 chunk 全部塞进 fusion。
        max_total = max(10, policy.max_next_hops * 8)
        ordered = ordered[:max_total]
        duration_ms = int((time.perf_counter() - started) * 1000)
        await emit_rag_event(
            self.event_sink,
            RagEvent(
                name=RagEventName.GRAPH_END,
                payload={
                    "mode": "chunk_refs",
                    "seed_count": len(seed_entities),
                    "kb_count": len(ids),
                    "seed_hit_kb_count": len(seed_kbs),
                    "next_hop_count": len(next_hop_names),
                    "next_hop_kb_count": len(next_hop_kbs),
                    "chunk_count": len(ordered),
                    "duration_ms": duration_ms,
                },
                trace_id=trace_id,
                duration_ms=duration_ms,
            ),
        )
        return ordered
