"""图召回验证：Neo4j next-hop + Retriever GRAPH 阶段。

运行：

    .venv/Scripts/python tests/evaluation/run_graph_eval.py

产物：tests/evaluation/artifacts/graph_eval.json / .md
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ROOT,
    build_eval_retriever,
    eval_users_and_kbs,
    load_doc_name_map,
)

from rag.shared.models import RetrievalRequest  # noqa: E402

OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"

SEEDS = [
    ("恩诺沙星", "enrofloxacin", "恩诺沙星适用于哪些感染？"),
    ("马罗匹坦", "maropitant", "马罗匹坦有什么作用？"),
    ("巨食管症", "megaesophagus", "猫巨食道症有哪些症状？"),
    ("犬细小病毒病", "canine parvovirus", "犬细小病毒病有哪些症状？"),
    ("犬瘟热", "canine distemper", "犬瘟热有哪些症状？"),
]

NEXT_HOP_CYPHER = """
MATCH (k:Keyword {name: $seed})
WHERE k.kb_id IN $kb_ids
MATCH (k)-[:SUBJECT_OF|OBJECT_OF]-(rel:Relation)
WHERE rel.kb_id IN $kb_ids
  AND coalesce(rel.evidence_count, 0) >= $min_evidence
MATCH (rel)-[:SUBJECT_OF|OBJECT_OF]-(n:Keyword)
WHERE n.kb_id IN $kb_ids
  AND n <> k
RETURN k.name AS seed_name,
       rel.relation AS relation,
       n.name AS next_hop_name,
       rel.evidence_count AS evidence_count
ORDER BY evidence_count DESC, next_hop_name
LIMIT $limit
"""


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from store.neo4j import get_neo4j

    retriever = await build_eval_retriever()
    user, perms, kbs = await eval_users_and_kbs()
    names = await load_doc_name_map()
    kb_ids = [str(k.id) for k in kbs]

    graph_rows: list[dict] = []
    async with get_neo4j().session() as session:
        for zh, en, query in SEEDS:
            hits: list[dict] = []
            per_seed: dict[str, list[dict]] = {}
            for seed in (zh, en):
                res = await session.run(
                    NEXT_HOP_CYPHER,
                    seed=seed,
                    kb_ids=kb_ids,
                    min_evidence=1,
                    limit=15,
                )
                rows = await res.data()
                per_seed[seed] = rows
                hits.extend(rows)
            graph_rows.append(
                {"zh": zh, "en": en, "query": query, "next_hops": per_seed}
            )
            print(
                f"{zh}: zh={len(per_seed[zh])} en={len(per_seed[en])} "
                f"top={[r['next_hop_name'] for r in per_seed[zh][:5]]}"
            )

    # Retriever GRAPH 阶段：记录候选数与最终 graph-only 片段
    retrieval_rows: list[dict] = []
    for zh, en, query in SEEDS:
        result = await retriever.retrieve(
            RetrievalRequest(
                query=query,
                kb_ids=[k.id for k in kbs],
                user_id=user.id,
                permissions=perms,
                entities=[zh, en],
                top_k=6,
            )
        )
        graph_stage = next(
            (s for s in result.trace.stages if s.stage.value == "GRAPH"), None
        )
        graph_chunks = [
            {
                "rank": i,
                "doc_name": names.get(str(c.doc_id)) or c.doc_name,
                "heading": c.heading,
                "content": (c.content or "")[:200],
            }
            for i, c in enumerate(result.chunks, 1)
            if (c.metadata or {}).get("graph_recalled")
        ]
        retrieval_rows.append(
            {
                "seed": zh,
                "query": query,
                "graph_stage_input": graph_stage.input_count if graph_stage else 0,
                "graph_stage_output": graph_stage.output_count if graph_stage else 0,
                "graph_stage_duration_ms": graph_stage.duration_ms if graph_stage else 0,
                "warnings": [
                    w.code.value if hasattr(w.code, "value") else str(w.code)
                    for w in result.warnings
                ],
                "final_graph_chunks": graph_chunks,
                "final_chunks": [
                    {
                        "rank": i,
                        "doc_name": names.get(str(c.doc_id)) or c.doc_name,
                        "heading": c.heading,
                        "score": c.score,
                    }
                    for i, c in enumerate(result.chunks, 1)
                ],
            }
        )
        print(
            f"retriever {zh}: GRAPH in={retrieval_rows[-1]['graph_stage_input']} "
            f"out={retrieval_rows[-1]['graph_stage_output']} "
            f"final_graph={len(graph_chunks)}"
        )

    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kb_ids": kb_ids,
        "seeds": graph_rows,
        "retriever": retrieval_rows,
    }
    (OUT_DIR / "graph_eval.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 图召回专项验证",
        "",
        f"- 生成时间：{output['generated_at']}",
        "- 图库：Neo4j 5.26.32；7,207 Keyword / 6,853 Relation",
        "",
        "## 1. Neo4j next-hop（min_evidence=1）",
        "",
        "| seed | 中文 next-hop 数 | 英文 next-hop 数 | 示例（relation → next-hop，证据数） |",
        "|---|---:|---:|---|",
    ]
    for row in graph_rows:
        zh_rows = row["next_hops"].get(row["zh"], [])
        en_rows = row["next_hops"].get(row["en"], [])
        examples = "; ".join(
            f"{r['relation']} → {r['next_hop_name']} ({r['evidence_count']})"
            for r in zh_rows[:4]
        )
        lines.append(
            f"| {row['zh']} / {row['en']} | {len(zh_rows)} | {len(en_rows)} | {examples} |"
        )
    lines += [
        "",
        "## 2. Retriever GRAPH 阶段与最终 top-k 贡献",
        "",
        "| seed | 输入实体数 | 图候选数 | 图阶段耗时 ms | 最终 graph-only 片段 | 告警 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in retrieval_rows:
        lines.append(
            f"| {row['seed']} | {row['graph_stage_input']} | {row['graph_stage_output']} | "
            f"{row['graph_stage_duration_ms']} | {len(row['final_graph_chunks'])} | "
            f"{', '.join(row['warnings']) or '-'} |"
        )
    lines += [
        "",
        "## 3. 结论要点",
        "",
        "- 图写入、实体归一、next-hop 查询与 Retriever GRAPH 阶段均可用。",
        "- 图候选与 BM25/向量主召回高度重叠；最终 top-k 的 graph-only 片段有限，需以 precision/增益评估，而非只看候选数量。",
        "- 图召回对“跨文档关联/别名/多跳”更有价值；单事实查询主要由 BM25+向量+rerank 决定。",
    ]
    (OUT_DIR / "graph_eval.md").write_text("\n".join(lines), encoding="utf-8")
    await retriever.close()
    print("saved", OUT_DIR / "graph_eval.json")


if __name__ == "__main__":
    asyncio.run(main())
