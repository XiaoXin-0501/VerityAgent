"""响应与压测：只读 API 吞吐 + 真实 Agent 并发（TTFT / 端到端 / 错误率 / token）。

运行：
    .venv/Scripts/python tests/evaluation/run_load_eval.py
产物：artifacts/load_eval.json / .md

注意：会真实调用模型并创建测试会话；并发级别控制在 4/8，避免对共享模型额度造成不可控压力。
"""

from __future__ import annotations

import concurrent.futures
import json
import statistics
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import API_BASE, ROOT, RO_USER, RO_PASSWORD, ApiClient, summarize_latency  # noqa: E402

OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"

HEAVY_Q = (
    "请对比犬瘟热、犬细小病毒病和猫瘟的病原、临床表现、治疗原则和疫苗程序，"
    "用表格总结，并给出知识库引用。"
)
LIGHT_Q = "2+2 等于几？只给结果。"


def _p(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def _latency(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 1) if values else 0,
        "p50": _p(values, 0.50),
        "p95": _p(values, 0.95),
        "p99": _p(values, 0.99),
        "max": round(max(values), 1) if values else 0,
    }


def _read_load(url: str, headers: dict[str, str] | None, total: int, concurrency: int) -> dict[str, Any]:
    latencies: list[float] = []
    errors: list[str] = []
    lock = threading.Lock()

    def one(_: int) -> None:
        started = time.perf_counter()
        try:
            with httpx.Client(timeout=30) as client:
                response = client.get(url, headers=headers or {})
            elapsed = (time.perf_counter() - started) * 1000
            with lock:
                latencies.append(elapsed)
                if response.status_code != 200:
                    errors.append(f"HTTP {response.status_code}")
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(str(exc))

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, range(total)))
    wall = time.perf_counter() - started
    return {
        "url": url,
        "total": total,
        "concurrency": concurrency,
        "wall_s": round(wall, 3),
        "rps": round(total / wall, 2) if wall else 0,
        "latency_ms": _latency(latencies),
        "errors": len(errors),
        "error_samples": errors[:5],
    }


def _agent_task(client: ApiClient, conversation_id: str, question: str, kind: str) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        result = client.run_stream(
            conversation_id, question, client_message_id=str(uuid.uuid4()), timeout=300
        )
        handle = result.get("handle") or {}
        run_id = handle.get("run_id", "")
        view = client.wait_run(run_id, timeout=60) if run_id else {}
        usage = view.get("usage") or {}
        messages = client.list_messages(conversation_id, limit=100)
        search_calls = sum(
            1
            for m in messages
            if m.get("role") == "tool" and m.get("name") == "search_kb"
        )
        return {
            "kind": kind,
            "status": view.get("status"),
            "http_status": result.get("http_status"),
            "ttft_ms": result.get("ttft_ms"),
            "duration_ms": result.get("duration_ms"),
            "wall_ms": round((time.perf_counter() - started) * 1000, 1),
            "answer_chars": len(result.get("text") or ""),
            "search_kb_calls": search_calls,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "cached_tokens": usage.get("cached_input_tokens", 0),
            "error": (result.get("final_event") or {}).get("data", {}).get("error")
            if result.get("final_event")
            else None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "kind": kind,
            "status": "error",
            "wall_ms": round((time.perf_counter() - started) * 1000, 1),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _run_batch(
    clients: list[ApiClient],
    conversations: list[str],
    questions: list[str],
    kinds: list[str],
) -> dict[str, Any]:
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(clients)) as pool:
        futures = [
            pool.submit(_agent_task, c, conv, q, kind)
            for c, conv, q, kind in zip(clients, conversations, questions, kinds)
        ]
        results = [f.result() for f in futures]
    wall = time.perf_counter() - started
    durations = [r["duration_ms"] for r in results if r.get("duration_ms")]
    ttfts = [r["ttft_ms"] for r in results if r.get("ttft_ms") is not None]
    return {
        "wall_s": round(wall, 2),
        "concurrency": len(clients),
        "completed": sum(1 for r in results if r.get("status") == "completed"),
        "errors": sum(1 for r in results if r.get("status") != "completed"),
        "duration_ms": _latency(durations),
        "ttft_ms": _latency(ttfts),
        "input_tokens": sum(r.get("input_tokens", 0) for r in results),
        "output_tokens": sum(r.get("output_tokens", 0) for r in results),
        "cached_tokens": sum(r.get("cached_tokens", 0) for r in results),
        "results": results,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    admin = ApiClient()
    output: dict[str, Any] = {}

    # 1) 只读 API 吞吐
    output["read_load"] = {
        "health": _read_load(f"{API_BASE}/health", None, total=100, concurrency=20),
        "conversations": _read_load(
            f"{API_BASE}/conversations?limit=20",
            {"Authorization": f"Bearer {admin.token}"},
            total=100,
            concurrency=20,
        ),
    }
    print("read_load", json.dumps(output["read_load"], ensure_ascii=False)[:500])

    # 2) Agent 并发：先用 2 个不同会话做基线，再做 4 并发、8 并发
    user_clients = [ApiClient(RO_USER, RO_PASSWORD) for _ in range(8)]

    def _fresh_conversation(client: ApiClient, title: str) -> str:
        """创建会话并用极短问候初始化，避免空会话复用导致并发请求落到同一会话。"""
        conv_id = client.create_conversation(title)["id"]
        client.run_sync(conv_id, "你好", client_message_id=str(uuid.uuid4()))
        return conv_id

    setup_started = time.perf_counter()
    conv_seq = [_fresh_conversation(user_clients[i], f"LOAD-SEQ-{i + 1}") for i in range(2)]
    conv4 = [_fresh_conversation(user_clients[i], f"LOAD-HEAVY4-{i + 1}") for i in range(4)]
    conv8 = [_fresh_conversation(user_clients[i], f"LOAD-MIX8-{i + 1}") for i in range(8)]
    output["setup_s"] = round(time.perf_counter() - setup_started, 2)
    print("load conversations ready:", conv_seq, conv4, conv8, "setup_s", output["setup_s"])

    baseline_qs = [HEAVY_Q, LIGHT_Q]
    output["agent_sequential"] = _run_batch(
        user_clients[:2], conv_seq, baseline_qs, ["heavy", "light"]
    )
    print("sequential", output["agent_sequential"]["completed"], output["agent_sequential"]["errors"])

    # 4 并发重问题（不同会话）
    output["agent_concurrent_4_heavy"] = _run_batch(
        user_clients[:4], conv4, [HEAVY_Q] * 4, ["heavy"] * 4
    )
    print("concurrent4", output["agent_concurrent_4_heavy"]["completed"], output["agent_concurrent_4_heavy"]["errors"])

    # 8 并发：4 重 + 4 轻（不同会话）
    questions = [HEAVY_Q] * 4 + [LIGHT_Q] * 4
    kinds = ["heavy"] * 4 + ["light"] * 4
    output["agent_concurrent_8_mixed"] = _run_batch(
        user_clients, conv8, questions, kinds
    )
    print("concurrent8", output["agent_concurrent_8_mixed"]["completed"], output["agent_concurrent_8_mixed"]["errors"])

    output["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (OUT_DIR / "load_eval.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# 响应与压测",
        "",
        "## 1. 只读 API 吞吐（无 LLM）",
        "",
        "| 端点 | 请求数 | 并发 | 墙钟 s | RPS | p50 ms | p95 ms | p99 ms | 错误 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in output["read_load"].items():
        lat = row["latency_ms"]
        lines.append(
            f"| {name} | {row['total']} | {row['concurrency']} | {row['wall_s']} | {row['rps']} | "
            f"{lat['p50']} | {lat['p95']} | {lat['p99']} | {row['errors']} |"
        )
    lines += [
        "",
        "## 2. Agent 并发",
        "",
        "| 场景 | 并发 | 完成/错误 | 墙钟 s | TTFT p50/p95 | 端到端 p50/p95/p99 | 输入/输出 token | 缓存 token |",
        "|---|---:|---|---:|---|---|---|---:|",
    ]
    for name in ("agent_sequential", "agent_concurrent_4_heavy", "agent_concurrent_8_mixed"):
        row = output[name]
        lines.append(
            f"| {name} | {row['concurrency']} | {row['completed']}/{row['errors']} | {row['wall_s']} | "
            f"{row['ttft_ms']['p50']}/{row['ttft_ms']['p95']} | "
            f"{row['duration_ms']['p50']}/{row['duration_ms']['p95']}/{row['duration_ms']['p99']} | "
            f"{row['input_tokens']}/{row['output_tokens']} | {row['cached_tokens']} |"
        )
    lines += [
        "",
        "## 3. 逐请求",
        "",
        "| 场景 | 类型 | 状态 | TTFT ms | 总 ms | 输入 | 缓存 | search_kb | 错误 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for name in ("agent_sequential", "agent_concurrent_4_heavy", "agent_concurrent_8_mixed"):
        for r in output[name]["results"]:
            lines.append(
                f"| {name} | {r.get('kind')} | {r.get('status')} | {r.get('ttft_ms')} | "
                f"{r.get('duration_ms')} | {r.get('input_tokens')} | {r.get('cached_tokens')} | "
                f"{r.get('search_kb_calls')} | {str(r.get('error') or '')[:80]} |"
            )
    (OUT_DIR / "load_eval.md").write_text("\n".join(lines), encoding="utf-8")
    for client in user_clients:
        client.close()
    admin.close()
    print("saved", OUT_DIR / "load_eval.json")


if __name__ == "__main__":
    main()
