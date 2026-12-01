"""记忆、会话压缩与跨会话回忆测试（10 轮真实对话）。

运行：

    .venv/Scripts/python tests/evaluation/run_memory_eval.py

使用只读用户 xiaobai，避免污染管理员的长期画像。产物：
- tests/evaluation/artifacts/memory_eval.json / .md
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
    "我有一只 8 岁的布偶猫叫豆豆，确诊肥厚型心肌病，目前没有胸腔积液。",
    "豆豆日常需要监测哪些指标？",
    "豆豆的静息呼吸率升高到多少需要尽快就医？",
    "我另外养了一只 3 岁的柯基叫旺财，最近三天反复呕吐。",
    "犬反复呕吐的常见病因和需要排查的项目有哪些？",
    "马罗匹坦对旺财这种情况有什么作用？使用时要注意什么？",
    "请分别总结豆豆和旺财目前的情况，以及各自需要注意的事项。",
    "豆豆可以吃人用感冒药吗？",
    "旺财需要接种哪些疫苗？",
    "回顾我们这次对话，列出你记住的关于豆豆和旺财的信息。",
]


def _pg_stats(user_id: str, conversation_id: str) -> dict[str, Any]:
    """同步读取 PG（脚本内独立事件循环）。"""
    import asyncio as aio

    sys.path.insert(0, str(ROOT / "verity-agent"))
    if sys.platform == "win32":
        aio.set_event_loop_policy(aio.WindowsSelectorEventLoopPolicy())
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
                "SELECT value, revision, fact_count, facts_revision, updated_at "
                "FROM user_memory WHERE user_id = %s",
                (user_id,),
            )
            row = await cur.fetchone()
            out["user_memory"] = dict(row) if row else None
            cur = await conn.execute(
                "SELECT status, count(*) AS c FROM user_messages "
                "WHERE user_id = %s GROUP BY status",
                (user_id,),
            )
            out["user_messages"] = [dict(r) for r in await cur.fetchall()]
            cur = await conn.execute(
                "SELECT count(*) AS c, max(seq_no) AS max_seq "
                "FROM conversation_messages WHERE conversation_id = %s",
                (conversation_id,),
            )
            out["messages"] = dict(await cur.fetchone())
        await close_pg()
        return out

    return aio.run(_run())


def _weaviate_facts(user_id: str) -> dict[str, Any]:
    """读取 Weaviate UserFact 聚合数量（不依赖 LLM）。"""
    import urllib.request

    from config import settings

    url = f"http://{settings.weaviate.url}/v1/graphql"
    query = (
        "{ Aggregate { UserFact(where: {path: [\"user_id\"], operator: Equal, "
        'valueText: "' + user_id + '"}) { meta { count } } } }'
    )
    req = urllib.request.Request(
        url,
        data=json.dumps({"query": query}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        data = json.load(urllib.request.urlopen(req, timeout=10))
        return data
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = ApiClient(RO_USER, RO_PASSWORD)
    user_id = client.user["id"]
    conv = client.create_conversation("EVAL-MEMORY-10轮")
    print("user", client.user.get("username"), user_id, "conversation", conv["id"])

    turns: list[dict[str, Any]] = []
    previous_message_count = 0
    started_all = time.perf_counter()
    for index, question in enumerate(ROUNDS, 1):
        started = time.perf_counter()
        result = client.run_sync(
            conv["id"], question, client_message_id=str(uuid.uuid4())
        )
        duration = (time.perf_counter() - started) * 1000
        body = result.get("body") or {}
        messages = client.list_messages(conv["id"], limit=200)
        tool_delta = sum(
            1
            for m in messages[previous_message_count:]
            if m.get("role") == "tool" and m.get("name") == "search_kb"
        )
        previous_message_count = len(messages)
        answer = (
            (body.get("result") or {}).get("assistant_message") or {}
        ).get("content") or ""
        turns.append(
            {
                "round": index,
                "question": question,
                "http_status": result.get("http_status"),
                "status": body.get("status"),
                "answer_chars": len(answer),
                "answer_preview": answer[:400],
                "duration_ms": round(duration, 1),
                "search_kb_calls": tool_delta,
                "usage": (body.get("result") or {}).get("usage"),
                "error": body.get("error"),
            }
        )
        print(
            f"round {index}: {body.get('status')} {duration:.0f}ms "
            f"search={tool_delta} chars={len(answer)}"
        )

    # 等待后台压缩与记忆抽取
    stats: dict[str, Any] = {}
    deadline = time.time() + 150
    while time.time() < deadline:
        stats = _pg_stats(user_id, conv["id"])
        compression = (stats.get("summary") or {}).get("compression_count") or 0
        facts = (stats.get("user_memory") or {}).get("fact_count") or 0
        print(f"  waiting: compression={compression} facts={facts}")
        if compression >= 1 and facts >= 1:
            break
        time.sleep(15)

    stats = _pg_stats(user_id, conv["id"])
    facts = _weaviate_facts(user_id)

    # 跨会话回忆
    cross = client.create_conversation("EVAL-MEMORY-跨会话")
    cross_result = client.run_sync(
        cross["id"],
        "我之前说我家的猫叫什么名字？它有什么疾病？",
        client_message_id=str(uuid.uuid4()),
    )
    cross_body = cross_result.get("body") or {}
    cross_answer = (
        (cross_body.get("result") or {}).get("assistant_message") or {}
    ).get("content") or ""

    durations = [t["duration_ms"] for t in turns]
    summary = {
        "rounds": len(turns),
        "completed": sum(1 for t in turns if t["status"] == "completed"),
        "latency_ms": summarize_latency(durations),
        "search_kb_calls_total": sum(t["search_kb_calls"] for t in turns),
        "compression_count": (stats.get("summary") or {}).get("compression_count"),
        "covered_through_seq": (stats.get("summary") or {}).get("covered_through_seq"),
        "fact_count": (stats.get("user_memory") or {}).get("fact_count"),
        "user_messages": stats.get("user_messages"),
        "cross_conversation_recalled": "豆豆" in cross_answer,
        "cross_answer_preview": cross_answer[:600],
        "weaviate_facts": facts,
    }
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "user": client.user,
        "conversation_id": conv["id"],
        "total_duration_ms": round((time.perf_counter() - started_all) * 1000, 1),
        "turns": turns,
        "summary": summary,
        "pg_stats": stats,
        "cross_conversation": {
            "conversation_id": cross["id"],
            "http_status": cross_result.get("http_status"),
            "status": cross_body.get("status"),
            "answer": cross_answer,
            "usage": (cross_body.get("result") or {}).get("usage"),
        },
    }
    (OUT_DIR / "memory_eval.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    lines = [
        "# 记忆与压缩测试（10 轮）",
        "",
        f"- 用户：{client.user.get('username')}；会话：{conv['id']}",
        f"- 完成：{summary['completed']}/{summary['rounds']}",
        f"- 延迟 p50 / p95：{summary['latency_ms']['p50']} / {summary['latency_ms']['p95']} ms",
        f"- search_kb 总调用：{summary['search_kb_calls_total']}",
        f"- compression_count：{summary['compression_count']}；covered_through_seq：{summary['covered_through_seq']}",
        f"- fact_count：{summary['fact_count']}；user_messages 状态：{summary['user_messages']}",
        f"- 跨会话回忆“豆豆”：{'✅' if summary['cross_conversation_recalled'] else '❌'}",
        "",
        "## 逐轮",
        "",
        "| 轮 | 状态 | 延迟 ms | search_kb | 答案字符 | 输入 token | 输出 token |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for turn in turns:
        usage = turn.get("usage") or {}
        lines.append(
            f"| {turn['round']} | {turn['status']} | {turn['duration_ms']:.0f} | "
            f"{turn['search_kb_calls']} | {turn['answer_chars']} | "
            f"{usage.get('input_tokens', '-')} | {usage.get('output_tokens', '-')} |"
        )
    lines += [
        "",
        "## 跨会话回忆回答",
        "",
        "```text",
        summary["cross_answer_preview"],
        "```",
    ]
    (OUT_DIR / "memory_eval.md").write_text("\n".join(lines), encoding="utf-8")
    client.close()
    print("saved", OUT_DIR / "memory_eval.json")


if __name__ == "__main__":
    main()
