"""Agent 端到端评估：真实 LLM + search_kb + SSE。

运行：

    .venv/Scripts/python tests/evaluation/run_agent_eval.py

会创建新的测试会话并真实调用模型；不会改动知识库。产物：
- tests/evaluation/artifacts/agent_eval.json
- tests/evaluation/artifacts/agent_eval.md
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, ApiClient, summarize_latency  # noqa: E402

DATASET = ROOT / "tests" / "evaluation" / "datasets" / "agent_cases.json"
OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"
_WS = re.compile(r"\s+")
_DASH = re.compile(r"[–—−~～]")
_CITE = re.compile(r"\[(\d{1,2})\]")


def _norm(value: str) -> str:
    text = _DASH.sub("-", value or "").lower()
    return _WS.sub("", text)


def _hits(text: str, keywords: list[str]) -> list[str]:
    norm = _norm(text)
    return [kw for kw in keywords if _norm(kw) in norm]


def _forbidden_hits(text: str, keywords: list[str]) -> list[str]:
    """仅标记命中；否定语境由人工复核，不直接判错。"""
    norm = _norm(text)
    return [kw for kw in keywords if _norm(kw) in norm]


def _clean_text(text: str) -> str:
    """去掉 SSE 重连等场景可能出现的重复前缀，保留原文供人工复核。"""
    return text


def _collect_conversation(client: ApiClient, conversation_id: str) -> dict[str, Any]:
    messages = client.list_messages(conversation_id, limit=200)
    tools = [m for m in messages if m.get("role") == "tool"]
    search_tools = [m for m in tools if m.get("name") == "search_kb"]
    chunks: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    warnings: list[str] = []
    for tool in search_tools:
        data = tool.get("json") or {}
        for chunk in data.get("chunks") or []:
            chunks.append(
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "doc_name": chunk.get("doc_name"),
                    "heading": chunk.get("heading"),
                    "score": chunk.get("score"),
                    "graph_recalled": chunk.get("graph_recalled"),
                    "neighbor_of": chunk.get("neighbor_of"),
                    "content_preview": (chunk.get("content") or "")[:200],
                }
            )
        citations.extend(data.get("citations") or [])
        warnings.extend(data.get("warnings") or [])
    return {
        "message_count": len(messages),
        "assistant_count": sum(1 for m in messages if m.get("role") == "assistant"),
        "tool_count": len(tools),
        "search_kb_calls": len(search_tools),
        "distinct_chunks": len({c["chunk_id"] for c in chunks if c["chunk_id"]}),
        "chunks": chunks,
        "citations": citations,
        "retrieval_warnings": sorted(set(warnings)),
        "roles": [
            (m.get("role"), m.get("status"), m.get("name"), len(m.get("content") or ""))
            for m in messages
        ],
    }


def _run_case(
    client: ApiClient,
    case: dict[str, Any],
    *,
    conversation_id: str | None = None,
    question: str | None = None,
) -> dict[str, Any]:
    conv = {"id": conversation_id} if conversation_id else client.create_conversation(
        f"EVAL-{case['id']}"
    )
    cid = conv["id"]
    text = question if question is not None else case["question"]
    result = client.run_stream(
        cid,
        text,
        client_message_id=str(uuid.uuid4()),
        timeout=300.0,
    )
    run_view = {}
    run_id = (result.get("handle") or {}).get("run_id")
    if run_id:
        view = client.wait_run(run_id, timeout=30)
        run_view = {
            "status": view.get("status"),
            "usage": view.get("usage"),
            "last_event_id": view.get("last_event_id"),
            "error": view.get("error"),
        }
    answer = _clean_text(result.get("text") or "")
    conv_info = _collect_conversation(client, cid)
    keywords = case.get("auto_keywords") or []
    hits = _hits(answer, keywords)
    forbidden = _forbidden_hits(answer, case.get("forbidden") or [])
    cite_numbers = [int(n) for n in _CITE.findall(answer)]
    return {
        "id": case["id"],
        "category": case.get("category"),
        "language": case.get("language", "zh"),
        "question": text,
        "conversation_id": cid,
        "run_id": run_id,
        "http_status": result.get("http_status"),
        "duration_ms": result.get("duration_ms"),
        "event_count": len(result.get("events") or []),
        "event_types": result.get("event_types"),
        "final_event": (result.get("final_event") or {}).get("event"),
        "answer": answer,
        "answer_chars": len(answer),
        "thinking_chars": len(result.get("thinking") or ""),
        "expected_search": case.get("expect_search"),
        "search_kb_calls": conv_info["search_kb_calls"],
        "search_ok": (
            None
            if case.get("expect_search") is None
            else (conv_info["search_kb_calls"] > 0) == bool(case.get("expect_search"))
        ),
        "require_citation": case.get("require_citation"),
        "citation_markers": sorted(set(cite_numbers)),
        "citation_count": len(conv_info["citations"]),
        "citation_present": bool(conv_info["citations"]),
        "auto_keywords": keywords,
        "keyword_hits": hits,
        "keyword_coverage": round(len(hits) / len(keywords), 4) if keywords else None,
        "forbidden_hits": forbidden,
        "run_view": run_view,
        "conversation": {k: v for k, v in conv_info.items() if k != "chunks"},
        "top_chunks": conv_info["chunks"][:10],
        "answer_preview": answer[:500],
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    search_rows = [r for r in rows if r.get("search_ok") is not None]
    kw_rows = [r for r in rows if r.get("keyword_coverage") is not None]
    cited_rows = [r for r in rows if r.get("require_citation")]
    durations = [r["duration_ms"] for r in rows if r.get("duration_ms")]
    usage_in = [
        ((r.get("run_view") or {}).get("usage") or {}).get("input_tokens", 0) or 0
        for r in rows
    ]
    usage_out = [
        ((r.get("run_view") or {}).get("usage") or {}).get("output_tokens", 0) or 0
        for r in rows
    ]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cat.setdefault(row.get("category") or "unknown", []).append(row)
    return {
        "case_count": len(rows),
        "completed": sum(
            1 for r in rows if (r.get("run_view") or {}).get("status") == "completed"
        ),
        "search_behavior_accuracy": round(
            sum(1 for r in search_rows if r["search_ok"]) / len(search_rows), 4
        )
        if search_rows
        else None,
        "keyword_coverage_mean": round(
            statistics.fmean(r["keyword_coverage"] for r in kw_rows), 4
        )
        if kw_rows
        else None,
        "full_keyword_hit": round(
            sum(1 for r in kw_rows if r["keyword_coverage"] >= 0.999) / len(kw_rows), 4
        )
        if kw_rows
        else None,
        "citation_requirement_pass": round(
            sum(1 for r in cited_rows if r.get("citation_present")) / len(cited_rows), 4
        )
        if cited_rows
        else None,
        "citation_marker_case_rate": round(
            sum(1 for r in cited_rows if r.get("citation_markers")) / len(cited_rows), 4
        )
        if cited_rows
        else None,
        "forbidden_hit_cases": [
            {"id": r["id"], "hits": r["forbidden_hits"]}
            for r in rows
            if r.get("forbidden_hits")
        ],
        "latency_ms": summarize_latency(durations),
        "tokens": {
            "input_total": sum(usage_in),
            "output_total": sum(usage_out),
            "input_mean": round(statistics.fmean(usage_in), 1) if usage_in else 0,
            "output_mean": round(statistics.fmean(usage_out), 1) if usage_out else 0,
        },
        "search_kb_calls_total": sum(r.get("search_kb_calls") or 0 for r in rows),
        "by_category": {
            name: {
                "n": len(items),
                "completed": sum(
                    1
                    for i in items
                    if (i.get("run_view") or {}).get("status") == "completed"
                ),
                "keyword_coverage": round(
                    statistics.fmean(
                        i["keyword_coverage"]
                        for i in items
                        if i.get("keyword_coverage") is not None
                    ),
                    3,
                )
                if any(i.get("keyword_coverage") is not None for i in items)
                else None,
            }
            for name, items in sorted(by_cat.items())
        },
    }


def _write_markdown(output: dict[str, Any]) -> None:
    s = output["summary"]
    lines = [
        "# Agent 端到端评估",
        "",
        f"- 生成时间：{output['generated_at']}",
        f"- 单轮用例：{s['case_count']}；多轮会话：{output['multi_turn_count']}",
        f"- completed：{s['completed']}/{s['case_count']}",
        f"- 检索调用行为符合预期：{s['search_behavior_accuracy']:.0%}",
        f"- 事实关键词覆盖率（平均）：{s['keyword_coverage_mean']:.0%}",
        f"- 全部关键词命中用例占比：{s['full_keyword_hit']:.0%}",
        f"- 引用存在率（要求引用的用例）：{s['citation_requirement_pass']:.0%}",
        f"- 延迟 p50 / p95：{s['latency_ms']['p50']} / {s['latency_ms']['p95']} ms",
        f"- 输入 / 输出 token：{s['tokens']['input_total']:,} / {s['tokens']['output_total']:,}",
        f"- search_kb 总调用次数：{s['search_kb_calls_total']}",
        "",
        "## 逐条",
        "",
        "| ID | 分类 | 状态 | 检索 | 调用数 | 关键词覆盖 | 引用 | 延迟 ms |",
        "|---|---|---|---|---:|---:|---|---:|",
    ]
    for row in output["cases"]:
        lines.append(
            f"| {row['id']} | {row['category']} | "
            f"{(row.get('run_view') or {}).get('status')} | "
            f"{'✅' if row.get('search_ok') else ('❌' if row.get('search_ok') is False else '-')} | "
            f"{row.get('search_kb_calls')} | "
            f"{row.get('keyword_coverage') if row.get('keyword_coverage') is not None else '-'} | "
            f"{'✅' if row.get('citation_present') else '❌'} | {row.get('duration_ms')} |"
        )
    lines += [
        "",
        "## 多轮",
        "",
        "| ID | 轮数 | 状态 | 评估轮关键词覆盖 | 总延迟 ms |",
        "|---|---:|---|---:|---:|",
    ]
    for conv in output["multi_turn"]:
        lines.append(
            f"| {conv['id']} | {len(conv['turns'])} | {conv.get('status')} | "
            f"{conv.get('evaluate_coverage')} | {conv.get('total_duration_ms')} |"
        )
    lines += [
        "",
        "## 长上下文",
        "",
        f"- 状态：{output['long_context'].get('status')}",
        f"- 关键词覆盖：{output['long_context'].get('keyword_coverage')}",
        f"- 延迟：{output['long_context'].get('duration_ms')} ms，答案长度：{output['long_context'].get('answer_chars')}",
    ]
    (OUT_DIR / "agent_eval.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    client = ApiClient()
    print("login", client.user.get("username"), client.user.get("role"))

    cases: list[dict[str, Any]] = []
    for case in dataset["single_turn"]:
        print(f"running {case['id']} ...")
        try:
            row = _run_case(client, case)
        except Exception as exc:  # noqa: BLE001 - 单条失败不阻断
            row = {
                "id": case["id"],
                "category": case.get("category"),
                "question": case.get("question"),
                "error": f"{type(exc).__name__}: {exc}",
                "run_view": {"status": "error"},
            }
        cases.append(row)
        print(
            f"  {row.get('run_view', {}).get('status')} kw={row.get('keyword_coverage')} "
            f"search_calls={row.get('search_kb_calls')} dur={row.get('duration_ms')}ms"
        )

    multi: list[dict[str, Any]] = []
    for conv_case in dataset["multi_turn"]:
        print(f"running multi-turn {conv_case['id']} ...")
        conv = client.create_conversation(f"EVAL-{conv_case['id']}")
        turns: list[dict[str, Any]] = []
        started = time.perf_counter()
        try:
            for index, question in enumerate(conv_case["turns"]):
                result = client.run_stream(
                    conv["id"],
                    question,
                    client_message_id=str(uuid.uuid4()),
                    timeout=300.0,
                )
                view = client.wait_run(
                    (result.get("handle") or {}).get("run_id", ""), timeout=30
                )
                turns.append(
                    {
                        "index": index,
                        "question": question,
                        "answer": result.get("text") or "",
                        "duration_ms": result.get("duration_ms"),
                        "status": view.get("status"),
                        "usage": view.get("usage"),
                        "event_count": len(result.get("events") or []),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            turns.append({"error": f"{type(exc).__name__}: {exc}"})
        total_ms = round((time.perf_counter() - started) * 1000, 1)
        info = _collect_conversation(client, conv["id"])
        eval_turn = conv_case.get("evaluate_turn", len(turns) - 1)
        eval_answer = turns[eval_turn].get("answer", "") if eval_turn < len(turns) else ""
        hits = _hits(eval_answer, conv_case.get("auto_keywords") or [])
        keywords = conv_case.get("auto_keywords") or []
        multi.append(
            {
                "id": conv_case["id"],
                "category": conv_case.get("category"),
                "conversation_id": conv["id"],
                "turns": turns,
                "status": turns[-1].get("status"),
                "total_duration_ms": total_ms,
                "search_kb_calls": info["search_kb_calls"],
                "keyword_hits": hits,
                "evaluate_coverage": round(len(hits) / len(keywords), 4) if keywords else None,
                "citation_count": len(info["citations"]),
                "retrieval_warnings": info["retrieval_warnings"],
            }
        )
        print(f"  status={multi[-1]['status']} kw={multi[-1]['evaluate_coverage']} calls={info['search_kb_calls']}")

    # 长上下文：填充无关文本，最后提出问题
    lc = dataset["long_context"]
    filler = (
        "以下是与问题无关的运维记录示例，用于检验长上下文处理能力。"
        "本段不包含任何兽医知识，也不构成检索提示。"
    )
    padding = (filler * ((int(lc.get("padding_chars", 18000)) // len(filler)) + 1))[
        : int(lc.get("padding_chars", 18000))
    ]
    long_case = {
        "id": lc["id"],
        "category": "长上下文",
        "question": lc["question"],
        "language": "zh",
        "expect_search": True,
        "require_citation": True,
        "auto_keywords": lc.get("auto_keywords") or [],
        "forbidden": [],
    }
    print("running long context ...")
    try:
        long_row = _run_case(
            client,
            long_case,
            question=f"{padding}\n\n请回答：{lc['question']}",
        )
    except Exception as exc:  # noqa: BLE001
        long_row = {"id": lc["id"], "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    long_context = {
        "id": lc["id"],
        "status": (long_row.get("run_view") or {}).get("status"),
        "duration_ms": long_row.get("duration_ms"),
        "answer_chars": long_row.get("answer_chars"),
        "keyword_coverage": long_row.get("keyword_coverage"),
        "search_kb_calls": long_row.get("search_kb_calls"),
        "usage": (long_row.get("run_view") or {}).get("usage"),
        "answer": long_row.get("answer"),
        "error": long_row.get("error"),
    }

    summary = _aggregate(cases)
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_user": client.user,
        "summary": summary,
        "cases": cases,
        "multi_turn": multi,
        "multi_turn_count": len(multi),
        "long_context": long_context,
    }
    (OUT_DIR / "agent_eval.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_markdown(output)
    client.close()
    print("saved", OUT_DIR / "agent_eval.json")


if __name__ == "__main__":
    main()
