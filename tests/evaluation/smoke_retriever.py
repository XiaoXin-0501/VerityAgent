"""Retriever 直连烟测：验证评估装配可复用生产检索流水线。"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    build_eval_retriever,
    eval_users_and_kbs,
    load_doc_name_map,
)
from rag.shared.models import RetrievalRequest  # noqa: E402


async def main() -> None:
    retriever = await build_eval_retriever()
    user, perms, kbs = await eval_users_and_kbs()
    names = await load_doc_name_map()
    print("user", user.username, "perms", sorted(perms))
    print("kbs", [(k.name, str(k.id)) for k in kbs])
    result = await retriever.retrieve(
        RetrievalRequest(
            query="猫巨食道症的临床表现有哪些？",
            kb_ids=[k.id for k in kbs],
            user_id=user.id,
            permissions=perms,
            top_k=6,
        )
    )
    print("warnings", [w.code.value if hasattr(w.code, "value") else str(w.code) for w in result.warnings])
    print("duration_ms", result.duration_ms, "chunks", len(result.chunks))
    for i, chunk in enumerate(result.chunks, 1):
        print(
            i,
            round(chunk.score or 0, 4),
            chunk.bm25_score,
            chunk.vector_score,
            chunk.rerank_score,
            names.get(str(chunk.doc_id), chunk.doc_name),
            "|",
            chunk.heading,
        )
        print("   ", chunk.content[:160].replace("\n", " "))
    print("documents", {k: v.description for k, v in result.documents.items()})
    await retriever.close()


if __name__ == "__main__":
    asyncio.run(main())
