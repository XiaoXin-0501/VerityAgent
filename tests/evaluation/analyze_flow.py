"""从 flow.jsonl 提取评估 run 的 LLM/工具/Token 明细。

运行（在 run_agent_eval.py 之后）：

    .venv/Scripts/python tests/evaluation/analyze_flow.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, summarize_latency  # noqa: E402

OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"
FLOW_CANDIDATES = [
    Path("D:/verityAgent日志/flow.jsonl.1"),
    Path("D:/verityAgent日志/flow.jsonl"),
    ROOT / "verity-agent" / "logs" / "flow.jsonl.1",
    ROOT / "verity-agent" / "logs" / "flow.jsonl",
]


def _find_flows() -> list[Path]:
    return [path for path in FLOW_CANDIDATES if path.is_file()]


def main() -> None:
    flow_paths = _find_flows()
    if not flow_paths:
        raise SystemExit("未找到 flow.jsonl")
    flow_path = flow_paths[0]
    agent = json.loads((OUT_DIR / "agent_eval.json").read_text(encoding="utf-8"))
    run_ids: dict[str, str] = {}
    for case in agent["cases"]:
        if case.get("run_id"):
            run_ids[case["run_id"]] = case["id"]
    for conv in agent["multi_turn"]:
        # 多轮 run_id 未保存在 turns 中；通过 conversation_id 识别
        for turn in conv.get("turns", []):
            if turn.get("run_id"):
                run_ids[turn["run_id"]] = f"{conv['id']}-{turn['index'] + 1}"
    if agent.get("long_context", {}).get("run_id"):
        run_ids[agent["long_context"]["run_id"]] = agent["long_context"]["id"]

    events_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    conv_labels = {
        conv["conversation_id"]: conv["id"] for conv in agent.get("multi_turn", [])
    }
    events_by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_events: set[tuple] = set()
    for path in flow_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (
                    event.get("run_id"),
                    event.get("seq"),
                    event.get("event"),
                    event.get("call_id"),
                )
                if key in seen_events:
                    continue
                seen_events.add(key)
                run_id = event.get("run_id")
                if run_id in run_ids:
                    events_by_run[run_id].append(event)
                elif event.get("conversation_id") in conv_labels:
                    events_by_conv[event["conversation_id"]].append(event)

    multi_turn_rows: list[dict[str, Any]] = []
    for conversation_id, events in events_by_conv.items():
        run_ids_in_conv = sorted(
            {e.get("run_id") for e in events if e.get("run_id")}
        )
        llm_responses = [e for e in events if e.get("event") == "llm.response"]
        tool_calls = [e for e in events if e.get("event") == "tool.call"]
        runs = [e for e in events if e.get("event") == "run.end"]
        multi_turn_rows.append(
            {
                "label": conv_labels[conversation_id],
                "conversation_id": conversation_id,
                "runs": len(run_ids_in_conv),
                "completed": sum(1 for r in runs if r.get("status") == "completed"),
                "llm_calls": len([e for e in events if e.get("event") == "llm.request"]),
                "tool_calls": len(tool_calls),
                "tool_names": dict(Counter(e.get("tool_name") for e in tool_calls)),
                "input_tokens": sum(
                    (r.get("usage") or {}).get("input_tokens", 0) or 0 for r in runs
                ),
                "cached_tokens": sum(
                    (r.get("usage") or {}).get("cached_input_tokens", 0) or 0
                    for r in runs
                ),
                "run_statuses": [r.get("status") for r in runs],
            }
        )

    rows: list[dict[str, Any]] = []
    for run_id, label in sorted(run_ids.items(), key=lambda x: x[1]):
        events = events_by_run.get(run_id, [])
        if not events:
            continue
        llm_requests = [e for e in events if e.get("event") == "llm.request"]
        llm_responses = [e for e in events if e.get("event") == "llm.response"]
        tool_calls = [e for e in events if e.get("event") == "tool.call"]
        run_end = next((e for e in events if e.get("event") == "run.end"), {})
        cache_hit_tokens = sum(
            (r.get("usage") or {}).get("cached_input_tokens", 0) or 0 for r in llm_responses
        )
        input_tokens = sum(
            (r.get("usage") or {}).get("input_tokens", 0) or 0 for r in llm_responses
        )
        rows.append(
            {
                "label": label,
                "run_id": run_id,
                "status": run_end.get("status"),
                "duration_ms": run_end.get("duration_ms"),
                "llm_calls": len(llm_requests),
                "llm_responses": len(llm_responses),
                "tool_calls": len(tool_calls),
                "tool_names": dict(Counter(e.get("tool_name") for e in tool_calls)),
                "llm_latency_ms": [r.get("latency_ms") for r in llm_responses if r.get("latency_ms")],
                "usage": run_end.get("usage"),
                "provider_input_tokens": input_tokens,
                "provider_cached_tokens": cache_hit_tokens,
                "cache_token_ratio": round(cache_hit_tokens / input_tokens, 4)
                if input_tokens
                else 0.0,
                "warning_count": run_end.get("warning_count"),
            }
        )

    tool_counter: Counter[str] = Counter()
    for row in rows:
        tool_counter.update(row["tool_names"])
    llm_latencies = [x for row in rows for x in row["llm_latency_ms"]]
    total_input = sum(row["provider_input_tokens"] for row in rows)
    total_cached = sum(row["provider_cached_tokens"] for row in rows)
    summary = {
        "runs": len(rows),
        "completed": sum(1 for row in rows if row["status"] == "completed"),
        "llm_calls_total": sum(row["llm_calls"] for row in rows),
        "llm_calls_per_run": round(
            statistics.fmean([row["llm_calls"] for row in rows]), 2
        )
        if rows
        else 0,
        "tool_calls_total": sum(row["tool_calls"] for row in rows),
        "tool_calls_per_run": round(
            statistics.fmean([row["tool_calls"] for row in rows]), 2
        )
        if rows
        else 0,
        "tool_name_counts": dict(tool_counter),
        "provider_input_tokens": total_input,
        "provider_cached_tokens": total_cached,
        "cache_token_ratio": round(total_cached / total_input, 4) if total_input else 0,
        "llm_latency_ms": summarize_latency(llm_latencies),
    }
    output = {
        "flow_path": str(flow_path),
        "summary": summary,
        "runs": rows,
        "multi_turn": multi_turn_rows,
    }
    (OUT_DIR / "flow_summary.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Flow 日志汇总（评估 run）",
        "",
        f"- flow：`{flow_path}`",
        f"- run 数：{summary['runs']}，completed：{summary['completed']}",
        f"- LLM 调用：{summary['llm_calls_total']} 次（平均 {summary['llm_calls_per_run']}/run）",
        f"- 工具调用：{summary['tool_calls_total']} 次（平均 {summary['tool_calls_per_run']}/run）",
        f"- 工具分布：{summary['tool_name_counts']}",
        f"- provider 输入 token：{total_input:,}；缓存命中 token：{total_cached:,}；"
        f"缓存比例 {summary['cache_token_ratio']:.1%}",
        f"- LLM 单次延迟 p50/p95：{summary['llm_latency_ms']['p50']}/{summary['llm_latency_ms']['p95']} ms",
        "",
        "| 用例 | 状态 | run 时长 ms | LLM 次数 | 工具次数 | 工具 | 输入 token | 缓存 token | 缓存比 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        usage = row.get("usage") or {}
        lines.append(
            f"| {row['label']} | {row['status']} | {row.get('duration_ms') or 0} | "
            f"{row['llm_calls']} | {row['tool_calls']} | "
            f"{', '.join(f'{k}×{v}' for k, v in row['tool_names'].items()) or '-'} | "
            f"{usage.get('input_tokens', row['provider_input_tokens'])} | "
            f"{usage.get('cached_input_tokens', row['provider_cached_tokens'])} | "
            f"{row['cache_token_ratio']:.0%} |"
        )
    (OUT_DIR / "flow_summary.md").write_text("\n".join(lines), encoding="utf-8")
    if multi_turn_rows:
        lines += [
            "",
            "## 多轮会话（按 conversation 汇总）",
            "",
            "| 会话 | run 数 | completed | LLM 调用 | 工具调用 | 工具分布 | 输入 token | 缓存 token |",
            "|---|---:|---:|---:|---:|---|---:|---:|",
        ]
        for row in multi_turn_rows:
            lines.append(
                f"| {row['label']} | {row['runs']} | {row['completed']} | "
                f"{row['llm_calls']} | {row['tool_calls']} | "
                f"{', '.join(f'{k}×{v}' for k, v in row['tool_names'].items()) or '-'} | "
                f"{row['input_tokens']} | {row['cached_tokens']} |"
            )
        (OUT_DIR / "flow_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved", OUT_DIR / "flow_summary.json", summary)


if __name__ == "__main__":
    main()
