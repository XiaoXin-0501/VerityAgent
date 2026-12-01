"""在生产默认配置下寻找 graph-only 命中的问题（关系目标用同义/上位词提问，避免目标词进入基础召回）。"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, build_eval_retriever, eval_users_and_kbs, load_doc_name_map  # noqa: E402

from rag.shared.models import GraphExpansionPolicy, RetrievalRequest  # noqa: E402

CASES = [
    ("犬细小病毒病怎么预防？", ["犬细小病毒病", "canine parvovirus"]),
    ("犬细小病毒病和什么疫苗有关？", ["犬细小病毒病", "canine parvovirus"]),
    ("猫瘟怎么预防？", ["猫瘟", "猫泛白细胞减少症", "feline panleukopenia"]),
    ("恩诺沙星会让猫看不见吗？", ["恩诺沙星", "enrofloxacin"]),
    ("恩诺沙星会伤害猫的眼睛吗？", ["恩诺沙星", "enrofloxacin"]),
    ("马罗匹坦对坐车呕吐有用吗？", ["马罗匹坦", "maropitant"]),
    ("马罗匹坦能防晕车吗？", ["马罗匹坦", "maropitant"]),
    ("马罗匹坦注射液和片剂有什么不同？", ["马罗匹坦", "maropitant"]),
    ("犬瘟热怎么检测？", ["犬瘟热", "canine distemper"]),
    ("犬瘟热和血清学检测有什么关系？", ["犬瘟热", "canine distemper"]),
    ("巨食管症会造成食道扩张吗？", ["巨食管症", "megaesophagus"]),
    ("巨食管症会反流吗？", ["巨食管症", "megaesophagus"]),
    ("巨食管症可能和什么寄生虫有关？", ["巨食管症", "megaesophagus"]),
    ("犬瘟热会精神不好吗？", ["犬瘟热", "canine distemper"]),
    ("犬瘟热会拉血便吗？", ["犬瘟热", "canine distemper"]),
    ("犬瘟热和什么疫苗有关？", ["犬瘟热", "canine distemper"]),
]


async def main() -> None:
    retriever = await build_eval_retriever()
    user, perms, kbs = await eval_users_and_kbs()
    names = await load_doc_name_map()
    kb_ids = [k.id for k in kbs]
    rows = []
    for query, entities in CASES:
        result = await retriever.retrieve(
            RetrievalRequest(
                query=query, kb_ids=kb_ids, user_id=user.id, permissions=perms,
                entities=entities, top_k=6,
                graph=GraphExpansionPolicy(enabled=True, min_evidence=1),
            )
        )
        graph_stage = next((s for s in result.trace.stages if s.stage.value == "GRAPH"), None)
        g = [
            (i, names.get(str(c.doc_id)) or c.doc_name, c.heading, c.score, c.rerank_score)
            for i, c in enumerate(result.chunks, 1)
            if (c.metadata or {}).get("graph_recalled")
        ]
        rows.append(
            {
                "query": query,
                "next_hops": (graph_stage.metadata or {}).get("next_hops") if graph_stage else [],
                "graph_stage_out": graph_stage.output_count if graph_stage else 0,
                "graph_only": g,
                "final_docs": [
                    (i, names.get(str(c.doc_id)) or c.doc_name, c.heading, c.rerank_score)
                    for i, c in enumerate(result.chunks, 1)
                ],
                "warnings": [w.code.value for w in result.warnings],
            }
        )
        print(f"{'✅' if g else '  '} {query} next={len(rows[-1]['next_hops'])} graph_only={g}")
    Path(ROOT / "tests/evaluation/artifacts/graph_only_cases.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    await retriever.close()


if __name__ == "__main__":
    asyncio.run(main())
