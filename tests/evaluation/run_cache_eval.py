"""LLM 前缀缓存（prompt cache）测试。

DeepSeek / OpenAI 兼容模型会在 usage 中返回 cached_input_tokens；
本脚本通过 flow.jsonl 读取每次 LLM 调用的 usage，比较：
- 同一 run 内第 1 步 vs 后续工具步；
- 同一会话内第 1/2/3 次相同问题；
- 新建会话的首次调用（跨会话共享 system/memory 前缀）；
- 不同模型 / 不同用户画像下的首次调用；
- 长会话压缩前后的缓存比例（复用 long_chat_eval 数据）。

运行：
    .venv/Scripts/python tests/evaluation/run_cache_eval.py
产物：artifacts/cache_eval.json / .md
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
FLOW_PATHS = [Path("D:/verityAgent日志/flow.jsonl.1"), Path("D:/verityAgent日志/flow.jsonl")]

SIMPLE_Q = "请只回答一个词：猫甲亢的首选药物类别是什么？"
RAG_Q = "猫甲亢使用甲巯咪唑的起始剂量和最大日剂量是多少？"


def _flow_events(run_id: str) -> list[dict[str, Any]]:
    events = []
    seen = set()
    for path in FLOW_PATHS:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("run_id") != run_id:
                    continue
                key = (event.get("event"), event.get("seq"))
                if key in seen:
                    continue
                seen.add(key)
                events.append(event)
    return events


def _calls(run_id: str) -> list[dict[str, Any]]:
    events = _flow_events(run_id)
    responses = [e for e in events if e.get("event") == "llm.response"]
    calls = []
    for i, response in enumerate(responses, 1):
        usage = response.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or 0)
        cached = int(usage.get("cached_input_tokens") or 0)
        calls.append(
            {
                "call": i,
                "step_no": response.get("step_no"),
                "purpose": response.get("purpose"),
                "input_tokens": input_tokens,
                "cached_tokens": cached,
                "cache_ratio": round(cached / input_tokens, 4) if input_tokens else 0.0,
                "output_tokens": int(usage.get("output_tokens") or 0),
                "latency_ms": response.get("latency_ms"),
                "finish_reason": response.get("finish_reason"),
            }
        )
    return calls


def _one(
    client: ApiClient,
    conversation_id: str | None,
    question: str,
    *,
    title: str,
    model_id: str | None = None,
    stream: bool = True,
) -> dict[str, Any]:
    cid = conversation_id or client.create_conversation(title)["id"]
    started = time.perf_counter()
    if stream:
        result = client.run_stream(
            cid, question, client_message_id=str(uuid.uuid4()), timeout=300, model_id=model_id
        )
        run_id = (result.get("handle") or {}).get("run_id", "")
        view = client.wait_run(run_id, timeout=60)
        duration = result.get("duration_ms")
    else:
        result = client.run_sync(
            cid, question, client_message_id=str(uuid.uuid4()), model_id=model_id
        )
        body = result.get("body") or {}
        run_id = body.get("run_id", "")
        view = client.wait_run(run_id, timeout=60)
        duration = result.get("duration_ms")
    calls = _calls(run_id)
    usage = view.get("usage") or {}
    return {
        "conversation_id": cid,
        "run_id": run_id,
        "status": view.get("status"),
        "duration_ms": duration,
        "calls": calls,
        "run_usage": usage,
    }


def _summarize_run(run: dict[str, Any]) -> dict[str, Any]:
    calls = run.get("calls") or []
    inputs = sum(c["input_tokens"] for c in calls)
    cached = sum(c["cached_tokens"] for c in calls)
    return {
        "status": run.get("status"),
        "calls": len(calls),
        "input_tokens": inputs,
        "cached_tokens": cached,
        "cache_ratio": round(cached / inputs, 4) if inputs else 0.0,
        "first_call_ratio": calls[0]["cache_ratio"] if calls else None,
        "later_call_ratio_mean": round(
            statistics.fmean(c["cache_ratio"] for c in calls[1:]), 4
        )
        if len(calls) > 1
        else None,
        "call_ratios": [c["cache_ratio"] for c in calls],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = ApiClient(RO_USER, RO_PASSWORD)
    admin = ApiClient()
    scenarios: dict[str, Any] = {}

    # A) 同一会话连续 3 次相同简单问题（无 RAG）
    conv = client.create_conversation("CACHE-A-同会话重复")
    runs = [_one(client, conv["id"], SIMPLE_Q, title="unused") for _ in range(3)]
    scenarios["same_conversation_simple"] = {
        "question": SIMPLE_Q,
        "conversation_id": conv["id"],
        "runs": [_summarize_run(r) for r in runs],
        "raw": runs,
    }

    # B) 同一会话连续 3 次相同 RAG 问题（含工具步）
    conv_rag = client.create_conversation("CACHE-B-同会话RAG")
    runs = [_one(client, conv_rag["id"], RAG_Q, title="unused") for _ in range(3)]
    scenarios["same_conversation_rag"] = {
        "question": RAG_Q,
        "conversation_id": conv_rag["id"],
        "runs": [_summarize_run(r) for r in runs],
        "raw": runs,
    }

    # C) 3 个新会话的首次调用（共享 system/memory 前缀）
    runs = [_one(client, None, SIMPLE_Q, title=f"CACHE-C-新会话-{i}") for i in range(3)]
    scenarios["fresh_conversation_simple"] = {
        "question": SIMPLE_Q,
        "runs": [_summarize_run(r) for r in runs],
        "raw": runs,
    }

    # D) 不同模型首次调用（chat-main vs chat-no-thinking）
    runs = []
    for model in ("chat-main", "chat-no-thinking"):
        runs.append(
            _one(client, None, SIMPLE_Q, title=f"CACHE-D-{model}", model_id=model)
        )
    scenarios["model_first_call"] = {
        "question": SIMPLE_Q,
        "models": ["chat-main", "chat-no-thinking"],
        "runs": [_summarize_run(r) for r in runs],
        "raw": runs,
    }

    # E) 不同用户画像首次调用（xiaobai vs xiaoxin）
    runs = [
        _one(client, None, SIMPLE_Q, title="CACHE-E-xiaobai"),
        _one(admin, None, SIMPLE_Q, title="CACHE-E-xiaoxin"),
    ]
    scenarios["user_profile_first_call"] = {
        "question": SIMPLE_Q,
        "users": ["xiaobai", "xiaoxin"],
        "runs": [_summarize_run(r) for r in runs],
        "raw": runs,
    }

    # F) 多步 RAG 的逐调用缓存（一次 run）
    run = _one(client, None, RAG_Q, title="CACHE-F-多步")
    scenarios["multi_step_rag"] = {
        "question": RAG_Q,
        "run": _summarize_run(run),
        "raw": [run],
    }

    # G) 长会话缓存序列（读 long_chat_eval）
    long_path = OUT_DIR / "long_chat_eval.json"
    if long_path.is_file():
        long_data = json.loads(long_path.read_text(encoding="utf-8"))
        turns = long_data.get("turns") or []
        scenarios["long_conversation"] = {
            "conversation_id": long_data.get("conversation_id"),
            "per_turn": [
                {
                    "round": t["round"],
                    "input_tokens": t["input_tokens"],
                    "cached_tokens": t["cached_tokens"],
                    "cache_ratio": round(t["cached_tokens"] / t["input_tokens"], 4)
                    if t.get("input_tokens")
                    else 0,
                    "compression_count": None,
                }
                for t in turns
            ],
            "summary": long_data.get("summary", {}),
        }

    all_ratios = []
    for scenario in scenarios.values():
        for run_summary in scenario.get("runs") or [scenario.get("run")]:
            if run_summary:
                all_ratios.extend(
                    ratio for ratio in [run_summary.get("first_call_ratio")] if ratio is not None
                )
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "cache_ratio = cached_input_tokens / input_tokens（provider usage）；首次调用可能已命中跨请求 system/memory 前缀缓存。",
        "scenarios": scenarios,
    }
    (OUT_DIR / "cache_eval.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# LLM 前缀缓存测试",
        "",
        "> `cache_ratio = cached_input_tokens / input_tokens`，来自 provider usage。",
        "> DeepSeek 等模型会对稳定的 system / memory / history 前缀自动缓存；首次调用也可能已命中共享前缀。",
        "",
    ]
    for name, scenario in scenarios.items():
        lines += [f"## {name}", "", f"问题：`{scenario.get('question', '')}`", ""]
        run_list = scenario.get("runs") or ([scenario["run"]] if scenario.get("run") else [])
        if name == "long_conversation":
            lines += [
                "| 轮 | 输入 token | 缓存 token | 缓存比 |",
                "|---:|---:|---:|---:|",
            ]
            for item in scenario["per_turn"]:
                lines.append(
                    f"| {item['round']} | {item['input_tokens']} | {item['cached_tokens']} | {item['cache_ratio']:.0%} |"
                )
            lines.append("")
            continue
        lines += [
            "| run | 状态 | 调用数 | 首次比例 | 后续均值 | 总输入 | 总缓存 | 总比例 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for i, run_summary in enumerate(run_list, 1):
            lines.append(
                f"| {i} | {run_summary.get('status')} | {run_summary.get('calls')} | "
                f"{run_summary.get('first_call_ratio')} | {run_summary.get('later_call_ratio_mean')} | "
                f"{run_summary.get('input_tokens')} | {run_summary.get('cached_tokens')} | "
                f"{run_summary.get('cache_ratio')} |"
            )
        lines.append("")
    (OUT_DIR / "cache_eval.md").write_text("\n".join(lines), encoding="utf-8")
    client.close()
    admin.close()
    print("saved", OUT_DIR / "cache_eval.json")


if __name__ == "__main__":
    main()
