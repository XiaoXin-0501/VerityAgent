"""直连 Retriever 的检索质量评估。

运行：

    .venv/Scripts/python tests/evaluation/run_retrieval_eval.py

产物：
- tests/evaluation/artifacts/retrieval_eval.json：逐 query 明细与汇总
- tests/evaluation/artifacts/retrieval_eval.md：可读摘要（供测试报告引用）

不产生 LLM 对话成本；仅使用 embedding / rerank 与已建好的索引，不写入业务数据。
"""

from __future__ import annotations

import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    build_eval_retriever,
    eval_users_and_kbs,
    load_doc_name_map,
    summarize_latency,
)
from common import ROOT  # noqa: E402

from rag.shared.models import RetrievalRequest  # noqa: E402

DATASET = ROOT / "tests" / "evaluation" / "datasets" / "retrieval_queries.json"
OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"
TOP_K = 6
_WS = re.compile(r"\s+")


def _norm(value: str) -> str:
    return _WS.sub("", value or "").lower()


def _doc_matches(doc_name: str | None, expected: list[str]) -> bool:
    value = (doc_name or "").lower()
    return any(item.lower() in value for item in expected)


def _keyword_hits(text: str, keywords: list[str]) -> list[str]:
    norm = _norm(text)
    return [kw for kw in keywords if _norm(kw) in norm]


def _chunk_payload(chunk: Any, rank: int, names: dict[str, str]) -> dict[str, Any]:
    return {
        "rank": rank,
        "chunk_id": chunk.chunk_id,
        "doc_id": str(chunk.doc_id),
        "doc_name": names.get(str(chunk.doc_id)) or chunk.doc_name,
        "heading": chunk.heading,
        "heading_path": chunk.heading_path,
        "score": chunk.score,
        "bm25": chunk.bm25_score,
        "vector": chunk.vector_score,
        "rerank": chunk.rerank_score,
        "graph_recalled": bool((chunk.metadata or {}).get("graph_recalled")),
        "neighbor_of": (chunk.metadata or {}).get("neighbor_of"),
        "citation": chunk.citation.model_dump(mode="json") if chunk.citation else None,
        "content": chunk.content,
    }


def _eval_query(item: dict[str, Any], result: Any, names: dict[str, str]) -> dict[str, Any]:
    chunks = [_chunk_payload(c, i, names) for i, c in enumerate(result.chunks, 1)]
    expected_docs = item.get("expected_docs") or []
    expected_keywords = item.get("expected_keywords") or []
    doc_ranks = [
        c["rank"] for c in chunks if _doc_matches(c["doc_name"], expected_docs)
    ]
    joined_top = "\n".join(c["content"] for c in chunks)
    hits = _keyword_hits(joined_top, expected_keywords)
    # 事实级首条相关：包含至少一个关键词的片段；用于观察排序而非文档命中。
    fact_rank = next(
        (c["rank"] for c in chunks if _keyword_hits(c["content"], expected_keywords)),
        None,
    )
    # 引用一致性：citations 必须指向本次返回的 chunk（邻居不产生引用）。
    cited = {c.chunk_id for c in result.citations}
    returned = {c.chunk_id for c in result.chunks}
    citation_chunk_ids = {
        (c.get("citation") or {}).get("chunk_id") for c in chunks if c.get("citation")
    }
    return {
        "id": item["id"],
        "category": item.get("category"),
        "language": item.get("language"),
        "query": item["query"],
        "expected_docs": expected_docs,
        "expected_keywords": expected_keywords,
        "chunks": chunks,
        "doc_ranks": doc_ranks,
        "hit_at_1": bool(doc_ranks and doc_ranks[0] == 1),
        "hit_at_3": any(rank <= 3 for rank in doc_ranks),
        "hit_at_6": bool(doc_ranks),
        "doc_mrr": round(1.0 / doc_ranks[0], 4) if doc_ranks else 0.0,
        "fact_first_rank": fact_rank,
        "keyword_hits": hits,
        "keyword_coverage": round(len(hits) / len(expected_keywords), 4)
        if expected_keywords
        else 0.0,
        "warnings": [
            w.code.value if hasattr(w.code, "value") else str(w.code)
            for w in (result.warnings or [])
        ],
        "duration_ms": result.duration_ms,
        "cache_hit": result.trace.cache_hit,
        "candidate_count": result.trace.candidate_count,
        "final_count": result.trace.final_count,
        "stages": [
            {
                "stage": s.stage.value if hasattr(s.stage, "value") else str(s.stage),
                "input_count": s.input_count,
                "output_count": s.output_count,
                "duration_ms": s.duration_ms,
            }
            for s in result.trace.stages
        ],
        "timings_ms": result.trace.timings_ms,
        "channel": {
            "bm25_chunks": sum(1 for c in chunks if c["bm25"] is not None),
            "vector_chunks": sum(1 for c in chunks if c["vector"] is not None),
            "rerank_chunks": sum(1 for c in chunks if c["rerank"] is not None),
            "graph_chunks": sum(1 for c in chunks if c["graph_recalled"]),
            "neighbor_chunks": sum(1 for c in chunks if c["neighbor_of"]),
        },
        "citation_audit": {
            "cited": len(cited),
            "returned": len(returned),
            "citations_not_in_returned": sorted(cited - returned),
            "citation_chunk_ids_not_returned": sorted(
                cid for cid in citation_chunk_ids if cid and cid not in returned
            ),
        },
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def group(key: str) -> dict[str, Any]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            buckets[str(row.get(key) or "unknown")].append(row)
        return {
            name: {
                "n": len(items),
                "hit@1": round(sum(i["hit_at_1"] for i in items) / len(items), 3),
                "hit@3": round(sum(i["hit_at_3"] for i in items) / len(items), 3),
                "hit@6": round(sum(i["hit_at_6"] for i in items) / len(items), 3),
                "mrr@6": round(statistics.fmean(i["doc_mrr"] for i in items), 3),
                "keyword_coverage": round(
                    statistics.fmean(i["keyword_coverage"] for i in items), 3
                ),
                "p50_ms": summarize_latency([i["cold_ms"] for i in items])["p50"],
                "p95_ms": summarize_latency([i["cold_ms"] for i in items])["p95"],
            }
            for name, items in sorted(buckets.items())
        }

    cold = [r["cold_ms"] for r in rows]
    warm = [r["warm_ms"] for r in rows]
    return {
        "query_count": len(rows),
        "hit@1": round(sum(r["hit_at_1"] for r in rows) / len(rows), 4),
        "hit@3": round(sum(r["hit_at_3"] for r in rows) / len(rows), 4),
        "hit@6": round(sum(r["hit_at_6"] for r in rows) / len(rows), 4),
        "mrr@6": round(statistics.fmean(r["doc_mrr"] for r in rows), 4),
        "keyword_coverage": round(
            statistics.fmean(r["keyword_coverage"] for r in rows), 4
        ),
        "full_keyword_hit": round(
            sum(1 for r in rows if r["keyword_coverage"] >= 0.999) / len(rows), 4
        ),
        "citation_problem_queries": round(
            sum(
                1
                for r in rows
                if r["citation_audit"]["citations_not_in_returned"]
                or r["citation_audit"]["citation_chunk_ids_not_returned"]
            )
            / len(rows),
            4,
        ),
        "cold_latency_ms": summarize_latency(cold),
        "warm_latency_ms": summarize_latency(warm),
        "cache_hit_rate": round(sum(r["warm_cache_hit"] for r in rows) / len(rows), 4),
        "bm25_queries": sum(1 for r in rows if any(c["bm25"] is not None for c in r["chunks"])),
        "vector_queries": sum(1 for r in rows if any(c["vector"] is not None for c in r["chunks"])),
        "rerank_queries": sum(1 for r in rows if any(c["rerank"] is not None for c in r["chunks"])),
        "graph_queries": sum(1 for r in rows if any(c["graph_recalled"] for c in r["chunks"])),
        "neighbor_queries": sum(1 for r in rows if any(c["neighbor_of"] for c in r["chunks"])),
        "warning_counts": dict(
            Counter(w for r in rows for w in r["warnings"]).most_common()
        ),
        "by_category": group("category"),
        "by_language": group("language"),
    }


async def _flush_retrieval_cache() -> int:
    """只清检索相关缓存，确保首次调用是冷启动。"""
    from store.redis import get_redis

    client = get_redis().client
    deleted = 0
    for pattern in (
        "verity:cache:rag:retrieval:*",
        "verity:cache:rag:embedding:*",
    ):
        keys = [k async for k in client.scan_iter(match=pattern, count=500)]
        if keys:
            deleted += await client.delete(*keys)
    return deleted


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    retriever = await build_eval_retriever()
    user, permissions, kbs = await eval_users_and_kbs()
    names = await load_doc_name_map()
    kb_ids = [k.id for k in kbs]
    deleted = await _flush_retrieval_cache()
    print(f"cache flushed: {deleted} keys; kbs={len(kb_ids)} docs={len(names)}")

    rows: list[dict[str, Any]] = []
    for item in dataset["queries"]:
        extra: dict[str, Any] = {}
        if item.get("entities"):
            extra["entities"] = item["entities"]
        request = RetrievalRequest(
            query=item["query"],
            kb_ids=kb_ids,
            user_id=user.id,
            permissions=permissions,
            top_k=TOP_K,
            **extra,
        )
        started = time.perf_counter()
        try:
            result = await retriever.retrieve(request)
        except Exception as exc:  # noqa: BLE001 - 单条失败不阻断整批
            print(f"[{item['id']}] ERROR {type(exc).__name__}: {exc}")
            rows.append(
                {
                    "id": item["id"],
                    "category": item.get("category"),
                    "language": item.get("language"),
                    "query": item["query"],
                    "expected_docs": item.get("expected_docs", []),
                    "expected_keywords": item.get("expected_keywords", []),
                    "chunks": [],
                    "doc_ranks": [],
                    "hit_at_1": False,
                    "hit_at_3": False,
                    "hit_at_6": False,
                    "doc_mrr": 0.0,
                    "fact_first_rank": None,
                    "keyword_hits": [],
                    "keyword_coverage": 0.0,
                    "warnings": [],
                    "duration_ms": 0,
                    "cache_hit": False,
                    "cold_ms": round((time.perf_counter() - started) * 1000, 1),
                    "warm_ms": 0,
                    "warm_cache_hit": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        cold_ms = round((time.perf_counter() - started) * 1000, 1)
        row = _eval_query(item, result, names)
        row["cold_ms"] = cold_ms
        row["warm_ms"] = None
        row["warm_cache_hit"] = False

        # 立即重复一次，验证检索缓存；同时作为热路径延迟样本。
        started = time.perf_counter()
        try:
            warm = await retriever.retrieve(request)
            row["warm_ms"] = round((time.perf_counter() - started) * 1000, 1)
            row["warm_cache_hit"] = bool(warm.trace.cache_hit)
        except Exception as exc:  # noqa: BLE001
            row["warm_ms"] = round((time.perf_counter() - started) * 1000, 1)
            row["warm_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        print(
            f"[{item['id']}] hit@6={row['hit_at_6']} mrr={row['doc_mrr']:.3f} "
            f"kw={row['keyword_coverage']:.2f} cold={row['cold_ms']:.0f}ms "
            f"warm={row['warm_ms']:.0f}ms cache={row['warm_cache_hit']} "
            f"top={row['chunks'][0]['doc_name'] if row['chunks'] else '-'}"
        )

    # 权限：无权限用户不应看到任何 chunk
    try:
        denied = await retriever.retrieve(
            RetrievalRequest(
                query="猫甲亢的甲巯咪唑剂量",
                kb_ids=kb_ids,
                user_id=user.id,
                permissions=frozenset(),
                top_k=TOP_K,
            )
        )
        permission_check = {
            "chunks": len(denied.chunks),
            "warnings": [
                w.code.value if hasattr(w.code, "value") else str(w.code)
                for w in denied.warnings
            ],
        }
    except Exception as exc:  # noqa: BLE001
        permission_check = {"error": f"{type(exc).__name__}: {exc}"}

    # 无匹配知识库（不存在 kb id）也应在召回前拒绝
    try:
        from uuid import uuid4

        other = await retriever.retrieve(
            RetrievalRequest(
                query="猫甲亢",
                kb_ids=[uuid4()],
                user_id=user.id,
                permissions=permissions,
                top_k=TOP_K,
            )
        )
        unknown_kb_check = {
            "chunks": len(other.chunks),
            "warnings": [
                w.code.value if hasattr(w.code, "value") else str(w.code)
                for w in other.warnings
            ],
        }
    except Exception as exc:  # noqa: BLE001
        unknown_kb_check = {"error": f"{type(exc).__name__}: {exc}"}

    summary = _aggregate(rows)
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "top_k": TOP_K,
            "retriever": {
                "rerank_enabled": retriever.config.rerank_enabled,
                "graph_expansion_enabled": retriever.config.graph_expansion_enabled,
                "neighbors_enabled": retriever.config.neighbors_enabled,
                "max_context_tokens": retriever.config.max_context_tokens,
            },
        },
        "corpus": {
            "kb_count": len(kbs),
            "doc_count": len(names),
            "kb_names": [k.name for k in kbs],
        },
        "summary": summary,
        "permission_check": permission_check,
        "unknown_kb_check": unknown_kb_check,
        "queries": rows,
    }
    (OUT_DIR / "retrieval_eval.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_markdown(output)
    await retriever.close()
    print("saved", OUT_DIR / "retrieval_eval.json")


def _write_markdown(output: dict[str, Any]) -> None:
    s = output["summary"]
    lines: list[str] = [
        "# 检索质量评估（直连 Retriever）",
        "",
        f"- 生成时间：{output['generated_at']}",
        f"- 语料：{output['corpus']['kb_count']} 个知识库 / {output['corpus']['doc_count']} 个文档",
        f"- Query 数：{s['query_count']}，top_k={output['config']['top_k']}",
        "",
        "## 1. 总指标",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
        f"| Hit@1（期望文档） | {s['hit@1']:.2%} |",
        f"| Hit@3（期望文档） | {s['hit@3']:.2%} |",
        f"| Hit@6（期望文档） | {s['hit@6']:.2%} |",
        f"| MRR@6 | {s['mrr@6']:.4f} |",
        f"| 关键词覆盖率（平均） | {s['keyword_coverage']:.2%} |",
        f"| 全关键词命中 query 占比 | {s['full_keyword_hit']:.2%} |",
        f"| 引用一致性问题 query 占比 | {s['citation_problem_queries']:.2%} |",
        f"| 冷启动延迟 p50 / p95 | {s['cold_latency_ms']['p50']} / {s['cold_latency_ms']['p95']} ms |",
        f"| 缓存命中后 p50 / p95 | {s['warm_latency_ms']['p50']} / {s['warm_latency_ms']['p95']} ms |",
        f"| 第二次请求缓存命中率 | {s['cache_hit_rate']:.2%} |",
        f"| 含 BM25 通道结果的 query | {s['bm25_queries']}/{s['query_count']} |",
        f"| 含向量通道结果的 query | {s['vector_queries']}/{s['query_count']} |",
        f"| 含 rerank 分数的 query | {s['rerank_queries']}/{s['query_count']} |",
        f"| 含图召回片段的 query | {s['graph_queries']}/{s['query_count']} |",
        f"| 含邻居扩展片段的 query | {s['neighbor_queries']}/{s['query_count']} |",
        "",
        "## 2. 分类汇总",
        "",
        "| 分类 | n | Hit@1 | Hit@3 | Hit@6 | MRR@6 | 关键词覆盖 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in s["by_category"].items():
        lines.append(
            f"| {name} | {item['n']} | {item['hit@1']:.0%} | {item['hit@3']:.0%} | "
            f"{item['hit@6']:.0%} | {item['mrr@6']:.3f} | {item['keyword_coverage']:.0%} |"
        )
    lines += [
        "",
        "## 3. 逐条结果",
        "",
        "| ID | 分类 | 期望文档命中 | 首个期望文档排名 | MRR | 关键词覆盖 | 冷 ms | 热 ms | 缓存 | Top1 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in output["queries"]:
        top1 = row["chunks"][0]["doc_name"] if row["chunks"] else "-"
        lines.append(
            f"| {row['id']} | {row['category']} | {'✅' if row['hit_at_6'] else '❌'} | "
            f"{row['doc_ranks'][0] if row['doc_ranks'] else '-'} | {row['doc_mrr']:.3f} | "
            f"{row['keyword_coverage']:.0%} | {row.get('cold_ms', 0):.0f} | "
            f"{row.get('warm_ms') or 0:.0f} | {'✅' if row.get('warm_cache_hit') else '❌'} | "
            f"{(top1 or '')[:38]} |"
        )
    lines += [
        "",
        "## 4. 权限与边界",
        "",
        f"- 无权限用户：{json.dumps(output['permission_check'], ensure_ascii=False)}",
        f"- 不存在的知识库：{json.dumps(output['unknown_kb_check'], ensure_ascii=False)}",
        "",
        "## 5. 告警分布",
        "",
        "```json",
        json.dumps(s["warning_counts"], ensure_ascii=False, indent=2),
        "```",
    ]
    (OUT_DIR / "retrieval_eval.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
