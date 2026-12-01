"""API 修复性复测：F03/F16（原脚本环境问题）+ F10（已知缺陷）+ F20（SSE 重复抽查）。

运行：
    .venv/Scripts/python tests/evaluation/run_api_fix_check.py
"""

from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import API_BASE, ROOT, ApiClient  # noqa: E402

OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"
RESULTS: list[dict[str, Any]] = []


def record(tid: str, name: str, passed: bool, detail: Any) -> None:
    RESULTS.append({"id": tid, "name": name, "passed": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {tid} {name} :: {str(detail)[:400]}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    admin = ApiClient()

    # F03 修正：无 token 的新客户端
    with httpx.Client(base_url=API_BASE, timeout=30) as anon:
        no_token = anon.get("/conversations")
    bad = admin.http.post("/auth/login", json={"username": "xiaoxin", "password": "wrong"})
    record(
        "F03",
        "错误密码 401 / 无 token 401（修正测试客户端）",
        bad.status_code == 401 and no_token.status_code == 401,
        {"bad_password": bad.status_code, "no_token": no_token.status_code},
    )

    # F16 修正：两个不同会话（A 使用已有消息的会话；B 新建）
    conv_a = admin.create_conversation("FIX-F16-A")
    admin.run_sync(conv_a["id"], "你好", client_message_id=str(uuid.uuid4()))  # 让 A 非空
    conv_b = admin.create_conversation("FIX-F16-B")
    assert conv_a["id"] != conv_b["id"], "会话复用导致同一 id"
    results: dict[str, Any] = {}

    def _run(key: str, cid: str, question: str) -> None:
        results[key] = admin.run_sync(cid, question, client_message_id=str(uuid.uuid4()))

    t1 = threading.Thread(target=_run, args=("a", conv_a["id"], "猫甲亢的常用药是什么？"))
    t2 = threading.Thread(target=_run, args=("b", conv_b["id"], "犬细小病毒怎么支持治疗？"))
    t1.start(); t2.start(); t1.join(); t2.join()
    codes = {k: results[k].get("http_status") for k in ("a", "b")}
    record(
        "F16",
        "不同会话并发均完成（修正会话隔离）",
        all((results[k].get("body") or {}).get("status") == "completed" for k in ("a", "b")),
        {
            "codes": codes,
            "statuses": {
                k: (results[k].get("body") or {}).get("status") for k in ("a", "b")
            },
        },
    )

    # F10 幂等冲突：流式与非流式
    conv_idem = admin.create_conversation("FIX-F10")
    cmid = str(uuid.uuid4())
    first = admin.send_message(
        conv_idem["id"], "猫甲亢用什么药？", client_message_id=cmid, stream=True
    )
    admin.wait_run(first.json().get("run_id", ""), timeout=180)
    stream_conflict = admin.send_message(
        conv_idem["id"], "完全不同的内容：犬细小病毒怎么治？", client_message_id=cmid, stream=True
    )
    conv_sync = admin.create_conversation("FIX-F10-SYNC")
    cmid_sync = str(uuid.uuid4())
    admin.send_message(
        conv_sync["id"], "猫甲亢用什么药？", client_message_id=cmid_sync, stream=False
    )
    sync_conflict = admin.send_message(
        conv_sync["id"], "完全不同的内容：犬细小病毒怎么治？", client_message_id=cmid_sync, stream=False
    )
    record(
        "F10",
        "幂等冲突：流式/非流式均返回 409 IDEMPOTENCY_CONFLICT",
        stream_conflict.status_code == 409 and sync_conflict.status_code == 409,
        {
            "stream": {
                "http": stream_conflict.status_code,
                "code": (stream_conflict.json().get("error") or {}).get("code"),
                "body": stream_conflict.text[:200],
            },
            "sync": {
                "http": sync_conflict.status_code,
                "code": (sync_conflict.json().get("error") or {}).get("code"),
                "body": sync_conflict.text[:200],
            },
        },
    )

    # F20 SSE 重复事件抽查（10 次短回答）
    conv_dup = admin.create_conversation("FIX-F20-重复抽查")
    runs = []
    for i in range(10):
        stream = admin.run_stream(
            conv_dup["id"], f"你好，第 {i + 1} 次测试。", client_message_id=str(uuid.uuid4()), timeout=120
        )
        ids = [e["id"] for e in stream.get("events") or [] if e.get("id")]
        seqs = [int(x.rsplit(":", 1)[-1]) for x in ids]
        dup = [key for key, count in Counter(ids).items() if count > 1]
        dup_types = Counter(
            e["event"] for e in (stream.get("events") or []) if e.get("id") in set(dup)
        )
        messages = admin.list_messages(conv_dup["id"], limit=100)
        last_assistant = next(
            (m.get("content") for m in reversed(messages) if m.get("role") == "assistant" and m.get("content")),
            None,
        )
        runs.append(
            {
                "run": i + 1,
                "events": len(ids),
                "duplicate_ids": len(dup),
                "duplicate_types": dict(dup_types),
                "seq_min": min(seqs) if seqs else None,
                "seq_max": max(seqs) if seqs else None,
                "sse_chars": len(stream.get("text") or ""),
                "sse_matches_last_assistant": (stream.get("text") or "") == last_assistant,
            }
        )
    record(
        "F20",
        "SSE 重复事件抽查：10 次短回答无重复 id / 正文一致",
        all(r["duplicate_ids"] == 0 for r in runs)
        and all(r["sse_matches_last_assistant"] for r in runs),
        {
            "runs_with_duplicates": sum(1 for r in runs if r["duplicate_ids"]),
            "runs_text_mismatch": sum(1 for r in runs if not r["sse_matches_last_assistant"]),
            "runs": runs,
        },
    )

    summary = {
        "total": len(RESULTS),
        "passed": sum(1 for r in RESULTS if r["passed"]),
        "failed": sum(1 for r in RESULTS if not r["passed"]),
    }
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "summary": summary,
        "results": RESULTS,
    }
    (OUT_DIR / "api_fix_check.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# API 修复性复测",
        "",
        f"- 通过：{summary['passed']}/{summary['total']}",
        "",
        "| ID | 用例 | 结果 | 详情 |",
        "|---|---|---|---|",
    ]
    for row in RESULTS:
        lines.append(
            f"| {row['id']} | {row['name']} | {'✅' if row['passed'] else '❌'} | "
            f"{json.dumps(row['detail'], ensure_ascii=False)[:500]} |"
        )
    (OUT_DIR / "api_fix_check.md").write_text("\n".join(lines), encoding="utf-8")
    admin.close()
    print("summary", summary)


if __name__ == "__main__":
    main()
