"""压缩与回顾工具验证：在已有 10 轮会话上追加 8 轮长回答，触发摘要压缩。

运行（在 run_memory_eval.py 之后）：

    .venv/Scripts/python tests/evaluation/run_compression_eval.py

使用 xiaobai 的既有会话（conversation_id 从 memory_eval.json 读取；缺失则新建）。
产物：artifacts/compression_eval.json / .md
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RO_USER, RO_PASSWORD, ApiClient, summarize_latency  # noqa: E402

OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"

ROUNDS = [
    "请系统比较犬瘟热、犬细小病毒病和猫瘟（猫泛白细胞减少症）的病原、易感动物、临床表现、治疗原则和疫苗程序，用表格总结，并给出知识库引用。",
    "请详细说明猫慢性肾病（CKD）的 IRIS 分期阈值、蛋白尿亚分期、血压管理、血磷管理和常用药物，并标注证据来源。",
    "WSAVA 犬猫生殖管理指南对母犬绝育术式有哪些建议？请解释为什么不建议卵巢子宫次全切，以及可能的并发症。",
    "请列出犬猫常用心血管药物剂量：匹莫苯丹、呋塞米、依那普利、螺内酯，分别说明犬猫剂量、适应证和禁忌。",
    "猫甲状腺功能亢进的治疗方案有哪些？请详细说明甲巯咪唑的起始剂量、调整方法、最大剂量和监测要求。",
    "抗凝血灭鼠药中毒的完整处置流程是什么？请说明维生素 K1 的剂量、疗程、为什么要长疗程，以及重症如何配合血浆。",
    "请比较犬传染性气管支气管炎（犬窝咳）和猫上呼吸道感染综合征的病原、临床表现、治疗与预防。",
    "请回顾并总结：我们这十几轮讨论了哪些主题？关于豆豆和旺财，你记住了哪些信息？",
]


def _pg(conversation_id: str) -> dict[str, Any]:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    sys.path.insert(0, str(ROOT / "verity-agent"))
    from store.pg import close_pg, get_pg, init_pg

    async def _run() -> dict[str, Any]:
        await init_pg()
        out: dict[str, Any] = {}
        async with get_pg().connection() as conn:
            cur = await conn.execute(
                "SELECT summary_json, compression_count, covered_through_seq, updated_at "
                "FROM conversation_summaries WHERE conversation_id = %s",
                (conversation_id,),
            )
            row = await cur.fetchone()
            out["summary"] = dict(row) if row else None
            cur = await conn.execute(
                "SELECT count(*) AS c, max(seq_no) AS max_seq FROM conversation_messages "
                "WHERE conversation_id = %s",
                (conversation_id,),
            )
            out["messages"] = dict(await cur.fetchone())
        await close_pg()
        return out

    return asyncio.run(_run())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    memory = json.loads((OUT_DIR / "memory_eval.json").read_text(encoding="utf-8"))
    conversation_id = memory["conversation_id"]
    client = ApiClient(RO_USER, RO_PASSWORD)
    print("conversation", conversation_id)

    turns: list[dict[str, Any]] = []
    prev_count = len(client.list_messages(conversation_id, limit=200))
    for index, question in enumerate(ROUNDS, 11):
        started = time.perf_counter()
        result = client.run_sync(
            conversation_id, question, client_message_id=str(uuid.uuid4())
        )
        duration = (time.perf_counter() - started) * 1000
        body = result.get("body") or {}
        messages = client.list_messages(conversation_id, limit=200)
        searches = sum(
            1
            for m in messages[prev_count:]
            if m.get("role") == "tool" and m.get("name") == "search_kb"
        )
        prev_count = len(messages)
        answer = (
            ((body.get("result") or {}).get("assistant_message") or {}).get("content") or ""
        )
        turns.append(
            {
                "round": index,
                "question": question,
                "status": body.get("status"),
                "http_status": result.get("http_status"),
                "duration_ms": round(duration, 1),
                "search_kb_calls": searches,
                "answer_chars": len(answer),
                "usage": (body.get("result") or {}).get("usage"),
                "answer_preview": answer[:400],
            }
        )
        print(
            f"round {index}: {body.get('status')} {duration:.0f}ms "
            f"search={searches} chars={len(answer)}"
        )

    # 等待压缩
    stats: dict[str, Any] = {}
    deadline = time.time() + 240
    while time.time() < deadline:
        stats = _pg(conversation_id)
        count = (stats.get("summary") or {}).get("compression_count") or 0
        print("  waiting compression:", count)
        if count >= 1:
            break
        time.sleep(15)
    stats = _pg(conversation_id)
    summary_json = (stats.get("summary") or {}).get("summary_json") or {}
    topics = summary_json.get("topics") or []
    facts = summary_json.get("facts") or []
    user = summary_json.get("user_profile") or summary_json.get("profile") or {}

    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "conversation_id": conversation_id,
        "turns": turns,
        "compression": {
            "compression_count": (stats.get("summary") or {}).get("compression_count"),
            "covered_through_seq": (stats.get("summary") or {}).get("covered_through_seq"),
            "message_count": (stats.get("messages") or {}).get("c"),
            "topics": [
                {
                    "title": t.get("name") or t.get("title"),
                    "summary": (t.get("summary") or "")[:300],
                    "rounds": t.get("source_round_ids") or t.get("round_ids"),
                }
                for t in topics
            ],
            "topic_count": len(topics),
            "fact_count": len(facts),
            "facts": [
                {
                    "content": f.get("content"),
                    "confidence": f.get("confidence"),
                }
                for f in facts[:20]
            ],
            "profile_keys": list(user.keys()) if isinstance(user, dict) else [],
        },
        "latency_ms": summarize_latency([t["duration_ms"] for t in turns]),
        "search_kb_calls_total": sum(t["search_kb_calls"] for t in turns),
        "tokens": {
            "input_total": sum(
                (t.get("usage") or {}).get("input_tokens", 0) or 0 for t in turns
            ),
            "output_total": sum(
                (t.get("usage") or {}).get("output_tokens", 0) or 0 for t in turns
            ),
            "cached_total": sum(
                (t.get("usage") or {}).get("cached_input_tokens", 0) or 0 for t in turns
            ),
        },
    }
    (OUT_DIR / "compression_eval.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    lines = [
        "# 会话压缩验证（10 轮基础 + 8 轮长回答）",
        "",
        f"- 会话：{conversation_id}",
        f"- 压缩次数：{output['compression']['compression_count']}",
        f"- covered_through_seq：{output['compression']['covered_through_seq']} / "
        f"消息数 {output['compression']['message_count']}",
        f"- 摘要 topic 数：{output['compression']['topic_count']}；fact 数：{output['compression']['fact_count']}",
        f"- 延迟 p50 / p95：{output['latency_ms']['p50']} / {output['latency_ms']['p95']} ms",
        f"- 输入 / 输出 token：{output['tokens']['input_total']:,} / {output['tokens']['output_total']:,}；"
        f"缓存 token：{output['tokens']['cached_total']:,}",
        "",
        "## 压缩后的 topics",
        "",
        "| # | 主题 | 摘要 |",
        "|---:|---|---|",
    ]
    for i, topic in enumerate(output["compression"]["topics"], 1):
        lines.append(
            f"| {i} | {topic['title']} | {(topic['summary'] or '').replace('|', '/')[:200]} |"
        )
    lines += [
        "",
        "## 追加轮次",
        "",
        "| 轮 | 状态 | 延迟 ms | search_kb | 答案字符 | 输入 token | 缓存 token |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for turn in turns:
        usage = turn.get("usage") or {}
        lines.append(
            f"| {turn['round']} | {turn['status']} | {turn['duration_ms']:.0f} | "
            f"{turn['search_kb_calls']} | {turn['answer_chars']} | "
            f"{usage.get('input_tokens', '-')} | {usage.get('cached_input_tokens', '-')} |"
        )
    (OUT_DIR / "compression_eval.md").write_text("\n".join(lines), encoding="utf-8")
    client.close()
    print("saved", OUT_DIR / "compression_eval.json")


if __name__ == "__main__":
    main()
