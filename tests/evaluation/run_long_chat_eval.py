"""20 轮单会话长对话测试：TTFT、响应时间、token、缓存、压缩、工具、跨轮记忆。

运行：
    .venv/Scripts/python tests/evaluation/run_long_chat_eval.py
产物：artifacts/long_chat_eval.json / .md
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RO_USER, RO_PASSWORD, ApiClient, summarize_latency  # noqa: E402

OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"

ROUNDS = [
    "先记住：我的猫叫豆豆，8 岁，确诊肥厚型心肌病，目前没有胸腔积液；狗叫旺财，3 岁柯基，最近三天反复呕吐。",
    "豆豆日常需要监测哪些指标？",
    "旺财反复呕吐，需要排查哪些项目？",
    "马罗匹坦对犬呕吐有什么作用？片剂剂量和注意事项是什么？",
    "犬细小病毒病的支持治疗包括哪些？",
    "猫瘟和犬细小病毒病在处理原则上有什么异同？请用表格。",
    "刚才说的马罗匹坦，猫能用吗？剂量和犬一样吗？",
    "恩诺沙星对猫有什么特殊风险？犬的剂量是多少？",
    "猫慢性肾病如何分期管理？蛋白尿和血磷怎么处理？",
    "请列出犬猫常用心血管药物剂量：匹莫苯丹、呋塞米、依那普利。",
    "WSAVA 对母犬绝育术式有什么建议？为什么不建议卵巢子宫次全切？",
    "猫甲亢使用甲巯咪唑的起始剂量、最大日剂量和监测要求？",
    "抗凝血灭鼠药中毒的完整处置流程，包括维生素 K1 疗程和血浆。",
    "犬窝咳和猫上呼吸道感染的病原、症状和治疗有什么不同？",
    "猫杯状病毒怎么诊断？需要哪些样本和 PCR 方法？",
    "猫疱疹病毒核酸检测的样本采集和结果判定？",
    "犬瘟热疫苗多久加强一次？核心疫苗和狂犬疫苗分别怎么安排？",
    "请用表格总结豆豆和旺财目前的情况、监测要点和注意事项。",
    "我们这 19 轮讨论了哪些主题？请按主题归类。",
    "最后请给出：豆豆和旺财各自最重要的 3 条管理建议，以及本次讨论的 3 个最重要结论。",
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
                "SELECT compression_count, covered_through_seq, summary_json "
                "FROM conversation_summaries WHERE conversation_id = %s",
                (conversation_id,),
            )
            row = await cur.fetchone()
            if row:
                summary = row["summary_json"] or {}
                out["compression"] = {
                    "compression_count": row["compression_count"],
                    "covered_through_seq": row["covered_through_seq"],
                    "topics": [
                        (t.get("name"), (t.get("summary") or "")[:200])
                        for t in summary.get("topics") or []
                    ],
                    "facts": [
                        (f.get("content") or "")[:160]
                        for f in summary.get("facts") or []
                    ],
                }
            cur = await conn.execute(
                "SELECT count(*) AS c, max(seq_no) AS m FROM conversation_messages "
                "WHERE conversation_id = %s",
                (conversation_id,),
            )
            out["messages"] = dict(await cur.fetchone())
        await close_pg()
        return out

    return asyncio.run(_run())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = ApiClient(RO_USER, RO_PASSWORD)
    conv = client.create_conversation("EVAL-LONG-20")
    cid = conv["id"]
    print("conversation", cid)

    turns: list[dict[str, Any]] = []
    prev_count = 0
    started_all = time.perf_counter()
    for index, question in enumerate(ROUNDS, 1):
        result = client.run_stream(
            cid, question, client_message_id=str(uuid.uuid4()), timeout=300
        )
        run_id = (result.get("handle") or {}).get("run_id", "")
        view = client.wait_run(run_id, timeout=60)
        messages = client.list_messages(cid, limit=400)
        delta = messages[prev_count:]
        prev_count = len(messages)
        search_calls = sum(
            1 for m in delta if m.get("role") == "tool" and m.get("name") == "search_kb"
        )
        replay_calls = sum(
            1 for m in delta if m.get("role") == "tool" and m.get("name") == "get_tool_result"
        )
        conflict_calls = sum(
            1 for m in delta if m.get("role") == "tool" and m.get("name") == "resolve_chunk_conflict"
        )
        usage = view.get("usage") or {}
        answer = result.get("text") or ""
        turns.append(
            {
                "round": index,
                "question": question,
                "status": view.get("status"),
                "http_status": result.get("http_status"),
                "ttft_ms": result.get("ttft_ms"),
                "duration_ms": result.get("duration_ms"),
                "events": len(result.get("events") or []),
                "answer_chars": len(answer),
                "search_kb_calls": search_calls,
                "get_tool_result_calls": replay_calls,
                "resolve_chunk_conflict_calls": conflict_calls,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "cached_tokens": usage.get("cached_input_tokens", 0),
                "reasoning_tokens": usage.get("reasoning_tokens", 0),
                "answer_preview": answer[:300],
            }
        )
        cache_ratio = (
            turns[-1]["cached_tokens"] / turns[-1]["input_tokens"]
            if turns[-1]["input_tokens"]
            else 0
        )
        print(
            f"round {index:02d}: {view.get('status')} ttft={result.get('ttft_ms')}ms "
            f"total={result.get('duration_ms')}ms in={turns[-1]['input_tokens']} "
            f"cached={turns[-1]['cached_tokens']} ({cache_ratio:.0%}) "
            f"search={search_calls} replay={replay_calls} chars={len(answer)}"
        )
        if index % 5 == 0:
            stats = _pg(cid)
            print("  compression:", (stats.get("compression") or {}).get("compression_count"))

    # 等待压缩/记忆 worker 收尾
    stats: dict[str, Any] = {}
    deadline = time.time() + 180
    while time.time() < deadline:
        stats = _pg(cid)
        if (stats.get("compression") or {}).get("compression_count"):
            break
        time.sleep(10)
    stats = _pg(cid)

    inputs = [t["input_tokens"] for t in turns]
    durations = [t["duration_ms"] for t in turns]
    ttfts = [t["ttft_ms"] for t in turns if t.get("ttft_ms") is not None]
    cached = sum(t["cached_tokens"] for t in turns)
    total_in = sum(inputs)
    summary = {
        "rounds": len(turns),
        "completed": sum(1 for t in turns if t["status"] == "completed"),
        "ttft_ms": summarize_latency(ttfts),
        "duration_ms": summarize_latency(durations),
        "input_tokens_total": total_in,
        "output_tokens_total": sum(t["output_tokens"] for t in turns),
        "cached_tokens_total": cached,
        "cache_ratio": round(cached / total_in, 4) if total_in else 0,
        "cache_ratio_mean_per_turn": round(
            statistics.fmean(
                t["cached_tokens"] / t["input_tokens"] for t in turns if t["input_tokens"]
            ),
            4,
        )
        if total_in
        else 0,
        "search_kb_calls_total": sum(t["search_kb_calls"] for t in turns),
        "get_tool_result_calls_total": sum(t["get_tool_result_calls"] for t in turns),
        "resolve_chunk_conflict_calls_total": sum(
            t["resolve_chunk_conflict_calls"] for t in turns
        ),
        "compression": stats.get("compression"),
        "messages": stats.get("messages"),
        "input_tokens_series": inputs,
        "duration_series": durations,
        "ttft_series": [t.get("ttft_ms") for t in turns],
    }
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "conversation_id": cid,
        "user": client.user,
        "total_wall_ms": round((time.perf_counter() - started_all) * 1000, 1),
        "turns": turns,
        "summary": summary,
    }
    (OUT_DIR / "long_chat_eval.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# 20 轮单会话长对话测试",
        "",
        f"- 会话：{cid}",
        f"- 完成：{summary['completed']}/{summary['rounds']}",
        f"- TTFT p50 / p95：{summary['ttft_ms']['p50']} / {summary['ttft_ms']['p95']} ms",
        f"- 端到端 p50 / p95：{summary['duration_ms']['p50']} / {summary['duration_ms']['p95']} ms",
        f"- 输入 / 输出 token：{summary['input_tokens_total']:,} / {summary['output_tokens_total']:,}",
        f"- 缓存 token / 比例：{summary['cached_tokens_total']:,} / {summary['cache_ratio']:.1%}",
        f"- search_kb / get_tool_result / conflict：{summary['search_kb_calls_total']} / "
        f"{summary['get_tool_result_calls_total']} / {summary['resolve_chunk_conflict_calls_total']}",
        f"- 压缩：{(summary.get('compression') or {}).get('compression_count')} 次；"
        f"covered={(summary.get('compression') or {}).get('covered_through_seq')}；"
        f"topics={len((summary.get('compression') or {}).get('topics') or [])}；"
        f"facts={len((summary.get('compression') or {}).get('facts') or [])}",
        "",
        "| 轮 | 状态 | TTFT ms | 总 ms | 输入 token | 缓存 token | 缓存比 | search | replay | 答案字符 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in turns:
        ratio = t["cached_tokens"] / t["input_tokens"] if t["input_tokens"] else 0
        lines.append(
            f"| {t['round']} | {t['status']} | {t.get('ttft_ms') or '-'} | {t['duration_ms']:.0f} | "
            f"{t['input_tokens']} | {t['cached_tokens']} | {ratio:.0%} | "
            f"{t['search_kb_calls']} | {t['get_tool_result_calls']} | {t['answer_chars']} |"
        )
    lines += [
        "",
        "## 压缩摘要主题",
        "",
    ]
    for name, text in (summary.get("compression") or {}).get("topics") or []:
        lines.append(f"- **{name}**：{text}")
    (OUT_DIR / "long_chat_eval.md").write_text("\n".join(lines), encoding="utf-8")
    client.close()
    print("saved", OUT_DIR / "long_chat_eval.json")


if __name__ == "__main__":
    main()
