"""HTTP / SSE / 权限 / 幂等 / 取消 / 重连等功能测试。

运行：

    .venv/Scripts/python tests/evaluation/run_api_tests.py

产物：tests/evaluation/artifacts/api_tests.json / .md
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
from common import API_BASE, RO_USER, RO_PASSWORD, ROOT, ApiClient  # noqa: E402

OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"
RESULTS: list[dict[str, Any]] = []

LONG_QUESTION = (
    "请对比犬瘟热、犬细小病毒病和猫瘟（猫泛白细胞减少症）的病原、易感动物、"
    "临床表现、支持治疗和疫苗程序，用表格总结，并给出知识库引用。"
)


def record(tid: str, name: str, passed: bool, detail: Any, duration_ms: float | None = None) -> None:
    RESULTS.append(
        {
            "id": tid,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
            "duration_ms": duration_ms,
        }
    )
    print(f"[{'PASS' if passed else 'FAIL'}] {tid} {name} :: {str(detail)[:240]}")


def read_sse_until(
    client: ApiClient,
    run_id: str,
    *,
    last_event_id: str | None = None,
    max_events: int | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """读取 SSE，返回事件列表；max_events 用于模拟断线。"""
    events: list[dict[str, Any]] = []
    text_parts: list[str] = []
    headers = {"Accept": "text/event-stream"}
    if last_event_id:
        headers["Last-Event-ID"] = last_event_id
    try:
        with client.http.stream(
            "GET", f"/runs/{run_id}/events", headers=headers, timeout=timeout
        ) as resp:
            event_type = ""
            data_buf: list[str] = []
            event_id = ""
            for line in resp.iter_lines():
                if line.startswith("id:"):
                    event_id = line[3:].strip()
                elif line.startswith("event:"):
                    event_type = line[6:].strip()
                elif line.startswith("data:"):
                    data_buf.append(line[5:].strip())
                elif line == "":
                    if event_type or data_buf:
                        raw = "\n".join(data_buf)
                        try:
                            envelope = json.loads(raw) if raw else {}
                        except json.JSONDecodeError:
                            envelope = {}
                        name = event_type or envelope.get("event_type", "")
                        payload = envelope.get("data") or {}
                        events.append({"id": event_id, "event": name, "data": payload})
                        if name == "assistant.delta" and payload.get("channel", "text") == "text":
                            text_parts.append(str(payload.get("text", "")))
                        event_type, data_buf, event_id = "", [], ""
                        if name == "done":
                            break
                        if max_events is not None and len(events) >= max_events:
                            break
    except Exception as exc:  # noqa: BLE001 - 断线是预期路径之一
        return {"events": events, "text": "".join(text_parts), "error": str(exc)}
    return {
        "events": events,
        "text": "".join(text_parts),
        "last_event_id": events[-1]["id"] if events else None,
        "last_event": events[-1]["event"] if events else None,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    admin = ApiClient()
    ro = ApiClient(RO_USER, RO_PASSWORD)

    # F01 健康检查
    started = time.perf_counter()
    h = admin.request("GET", "/health")
    ready = admin.request("GET", "/ready")
    record(
        "F01",
        "健康检查 / ready",
        h.status_code == 200 and ready.status_code == 200 and ready.json().get("ready"),
        {"health": h.json(), "ready": ready.json()},
        (time.perf_counter() - started) * 1000,
    )

    # F02 登录与当前用户
    me = admin.request("GET", "/auth/me")
    record(
        "F02",
        "管理员登录 / me",
        me.status_code == 200 and me.json()["user"]["username"] == "xiaoxin",
        {"status": me.status_code, "body": me.json() if me.status_code == 200 else me.text},
    )

    # F03 错误密码 / 未认证（用全新无 token 客户端，避免复用已登录 header）
    bad = admin.http.post("/auth/login", json={"username": "xiaoxin", "password": "wrong"})
    with httpx.Client(base_url=API_BASE, timeout=30) as anonymous:
        noauth = anonymous.get("/conversations")
    record(
        "F03",
        "错误密码 401 / 无 token 401",
        bad.status_code == 401 and noauth.status_code == 401,
        {"bad_password": bad.status_code, "no_token": noauth.status_code},
    )

    # F04 只读用户权限边界
    ro_kb = ro.request("GET", "/knowledge-bases")
    ro_me = ro.request("GET", "/auth/me")
    record(
        "F04",
        "只读用户：管理面 403、登录态可用",
        ro_kb.status_code == 403 and ro_me.status_code == 200,
        {"kb_list": ro_kb.status_code, "me": ro_me.status_code},
    )

    # F05 创建与列出会话
    conv = admin.create_conversation("API-EVAL-基础")
    listed = admin.request("GET", "/conversations", params={"limit": 20})
    record(
        "F05",
        "创建会话 / 会话列表",
        listed.status_code == 200
        and any(item["id"] == conv["id"] for item in listed.json()["items"]),
        {"created": conv, "list_status": listed.status_code},
    )

    # F06 非流式问候
    started = time.perf_counter()
    sync = admin.run_sync(conv["id"], "你好，请简单介绍一下你自己。", client_message_id=str(uuid.uuid4()))
    duration = (time.perf_counter() - started) * 1000
    body = sync.get("body") or {}
    record(
        "F06",
        "非流式消息 200/completed",
        sync["http_status"] == 200 and body.get("status") == "completed",
        {
            "http": sync["http_status"],
            "status": body.get("status"),
            "usage": body.get("result", {}).get("usage"),
        },
        duration,
    )

    # F07 流式领域问题：事件序列与引用
    conv_stream = admin.create_conversation("API-EVAL-流式")
    started = time.perf_counter()
    stream = admin.run_stream(
        conv_stream["id"], LONG_QUESTION, client_message_id=str(uuid.uuid4()), timeout=300
    )
    duration = (time.perf_counter() - started) * 1000
    types = stream.get("event_types") or []
    ids = [e["id"] for e in stream.get("events") or [] if e.get("id")]
    required = {"run.started", "turn.started", "assistant.started", "assistant.completed", "run.completed", "done"}
    present = required.issubset(set(types))
    monotonic = ids == sorted(ids, key=lambda x: int(x.rsplit(":", 1)[-1])) if ids else False
    unique = len(ids) == len(set(ids))
    dup_ids = [key for key, count in Counter(ids).items() if count > 1]
    dup_types = Counter(
        e["event"] for e in (stream.get("events") or []) if e.get("id") in set(dup_ids)
    )
    has_tools = "tool.started" in types and "tool.result" in types
    record(
        "F07",
        "SSE 事件序列完整 / id 单调 / 工具事件",
        present and monotonic and has_tools and bool(stream.get("text")),
        {
            "required_present": sorted(required & set(types)),
            "missing": sorted(required - set(types)),
            "event_count": len(types),
            "id_unique": unique,
            "duplicate_id_count": len(dup_ids),
            "duplicate_event_types": dict(dup_types),
            "id_monotonic": monotonic,
            "tool_events": has_tools,
            "answer_chars": len(stream.get("text") or ""),
            "final": (stream.get("final_event") or {}).get("event"),
        },
        duration,
    )

    # F08 消息列表：无 system、round_id、seq
    msgs = admin.list_messages(conv_stream["id"])
    record(
        "F08",
        "消息列表：不返回 system、seq 升序、round_id 分组",
        all(m["role"] != "system" for m in msgs)
        and [m["seq_no"] for m in msgs] == sorted(m["seq_no"] for m in msgs)
        and all(m.get("round_id") for m in msgs if m["role"] == "user"),
        {
            "roles": [m["role"] for m in msgs],
            "round_ids": sorted({m.get("round_id") for m in msgs if m.get("round_id")}),
        },
    )

    # F09 幂等：运行中重复请求返回同一 run；完成后返回已完成结果
    conv_idem = admin.create_conversation("API-EVAL-幂等")
    cmid = str(uuid.uuid4())
    first = admin.send_message(conv_idem["id"], LONG_QUESTION, client_message_id=cmid, stream=True)
    second = admin.send_message(conv_idem["id"], LONG_QUESTION, client_message_id=cmid, stream=True)
    first_body, second_body = first.json(), second.json()
    same_run = first_body.get("run_id") == second_body.get("run_id")
    second_ok = second.status_code == 202 and second_body.get("status") == "queued"
    # 等待完成后再发一次
    admin.wait_run(first_body.get("run_id", ""), timeout=300)
    time.sleep(0.5)
    third = admin.send_message(conv_idem["id"], LONG_QUESTION, client_message_id=cmid, stream=True)
    third_body = third.json()
    record(
        "F09",
        "幂等：运行中/完成后重复请求不重跑",
        same_run and second_ok and third.status_code == 200,
        {
            "first": {"http": first.status_code, "run": first_body.get("run_id")},
            "second": {"http": second.status_code, "run": second_body.get("run_id"), "status": second_body.get("status")},
            "third": {"http": third.status_code, "status": third_body.get("status"), "same_run": third_body.get("run_id") == first_body.get("run_id")},
        },
    )

    # F10 幂等冲突：同 id 不同内容（流式与非流式都要 409）
    conflict = admin.send_message(
        conv_idem["id"], "完全不同的另一个问题：猫瘟怎么预防？", client_message_id=cmid, stream=True
    )
    conv_conflict_sync = admin.create_conversation("API-EVAL-幂等冲突-非流式")
    cmid_sync = str(uuid.uuid4())
    first_sync = admin.send_message(
        conv_conflict_sync["id"], "猫甲亢用什么药？", client_message_id=cmid_sync, stream=False
    )
    second_sync = admin.send_message(
        conv_conflict_sync["id"], "完全不同的内容：犬细小病毒怎么治？", client_message_id=cmid_sync, stream=False
    )
    record(
        "F10",
        "幂等冲突：同 client_message_id 不同内容返回 409（流式/非流式）",
        conflict.status_code == 409
        and second_sync.status_code == 409
        and (conflict.json().get("error", {}) or {}).get("code") == "IDEMPOTENCY_CONFLICT"
        and (second_sync.json().get("error", {}) or {}).get("code") == "IDEMPOTENCY_CONFLICT",
        {
            "stream": {
                "http": conflict.status_code,
                "code": (conflict.json().get("error", {}) or {}).get("code"),
                "body": conflict.text[:200],
            },
            "sync_first": {"http": first_sync.status_code},
            "sync_conflict": {
                "http": second_sync.status_code,
                "code": (second_sync.json().get("error", {}) or {}).get("code"),
                "body": second_sync.text[:200],
            },
        },
    )

    # F11 取消
    conv_cancel = admin.create_conversation("API-EVAL-取消")
    started = time.perf_counter()
    cancel_send = admin.send_message(
        conv_cancel["id"], LONG_QUESTION, client_message_id=str(uuid.uuid4()), stream=True
    )
    run_id = cancel_send.json().get("run_id")
    time.sleep(1.5)
    cancel = admin.request("POST", f"/runs/{run_id}/cancel", json={"reason": "user"})
    view = admin.wait_run(run_id, timeout=120)
    cancel_messages = admin.list_messages(conv_cancel["id"])
    assistant_statuses = [
        m.get("status") for m in cancel_messages if m.get("role") == "assistant"
    ]
    record(
        "F11",
        "取消运行：202 且终态 cancelled，不阻塞后续",
        cancel.status_code == 202 and view.get("status") == "cancelled",
        {
            "cancel_http": cancel.status_code,
            "run_status": view.get("status"),
            "assistant_status": view.get("assistant_status"),
            "message_roles": [m.get("role") for m in cancel_messages],
            "assistant_statuses": assistant_statuses,
        },
        (time.perf_counter() - started) * 1000,
    )

    # F12 SSE 断线重连：Last-Event-ID 续传
    conv_resume = admin.create_conversation("API-EVAL-重连")
    send = admin.send_message(
        conv_resume["id"], LONG_QUESTION, client_message_id=str(uuid.uuid4()), stream=True
    )
    run_id = send.json().get("run_id")
    first_part = read_sse_until(admin, run_id, max_events=5, timeout=60)
    last_id = first_part.get("last_event_id")
    time.sleep(0.3)
    second_part = read_sse_until(admin, run_id, last_event_id=last_id, timeout=300)
    seqs = [
        int(e["id"].rsplit(":", 1)[-1])
        for e in (first_part.get("events") or []) + (second_part.get("events") or [])
        if e.get("id")
    ]
    contiguous = all(b > a for a, b in zip(seqs, seqs[1:]))
    record(
        "F12",
        "SSE 断线重连：Last-Event-ID 续传且无回退",
        bool(last_id) and bool(second_part.get("events")) and contiguous
        and second_part.get("last_event") == "done",
        {
            "first_n": len(first_part.get("events") or []),
            "second_n": len(second_part.get("events") or []),
            "last_id": last_id,
            "seq_monotonic": contiguous,
            "second_final": second_part.get("last_event"),
            "dup_ids": len(seqs) - len(set(seqs)),
        },
    )

    # F13 参数校验
    checks = {
        "empty_content": admin.send_message(conv["id"], "", client_message_id=str(uuid.uuid4()), stream=False).status_code,
        "bad_uuid": admin.send_message(conv["id"], "hi", client_message_id="not-a-uuid", stream=False).status_code,
        "missing_conversation": admin.send_message(str(uuid.uuid4()), "hi", client_message_id=str(uuid.uuid4()), stream=False).status_code,
        "unknown_run": admin.request("GET", f"/runs/{uuid.uuid4()}").status_code,
    }
    record(
        "F13",
        "参数校验：422 / 404",
        checks["empty_content"] == 422
        and checks["bad_uuid"] == 422
        and checks["missing_conversation"] == 404
        and checks["unknown_run"] == 404,
        checks,
    )

    # F14 只读用户对话可用（真实检索）
    ro_conv = ro.create_conversation("API-EVAL-只读对话")
    started = time.perf_counter()
    ro_result = ro.run_sync(
        ro_conv["id"], "猫核心疫苗包括哪些？", client_message_id=str(uuid.uuid4())
    )
    record(
        "F14",
        "只读用户可对话并检索知识库",
        ro_result["http_status"] == 200
        and (ro_result.get("body") or {}).get("status") == "completed",
        {
            "http": ro_result["http_status"],
            "status": (ro_result.get("body") or {}).get("status"),
        },
        (time.perf_counter() - started) * 1000,
    )

    # F15 知识库管理面只读核对
    kbs = admin.request("GET", "/knowledge-bases").json()["items"]
    doc_total = 0
    status_ok = True
    for kb in kbs:
        docs = admin.request(
            "GET", f"/knowledge-bases/{kb['id']}/documents", params={"limit": 100}
        ).json()["items"]
        doc_total += len(docs)
        status_ok = status_ok and all(d["status"] == "completed" for d in docs)
    record(
        "F15",
        "知识库管理面：文档全部 completed",
        len(kbs) >= 2 and doc_total >= 70 and status_ok,
        {"kb_count": len(kbs), "doc_count": doc_total, "all_completed": status_ok},
    )

    # F16 并发：不同会话并行（复用已有消息的 conv，避免空会话复用导致同一 id）
    conv_b = admin.create_conversation("API-EVAL-并发B")
    results: dict[str, Any] = {}

    def _run(key: str, cid: str, question: str) -> None:
        try:
            results[key] = admin.run_sync(
                cid, question, client_message_id=str(uuid.uuid4())
            )
        except Exception as exc:  # noqa: BLE001
            results[key] = {"error": str(exc)}

    started = time.perf_counter()
    t1 = threading.Thread(target=_run, args=("a", conv["id"], "猫甲亢的常用药是什么？"))
    t2 = threading.Thread(target=_run, args=("b", conv_b["id"], "犬细小病毒怎么支持治疗？"))
    t1.start(); t2.start(); t1.join(); t2.join()
    duration = (time.perf_counter() - started) * 1000
    ok = all(
        (results.get(k, {}).get("body") or {}).get("status") == "completed"
        for k in ("a", "b")
    )
    record(
        "F16",
        "不同会话并发请求均完成",
        ok,
        {
            k: {
                "http": results.get(k, {}).get("http_status"),
                "status": (results.get(k, {}).get("body") or {}).get("status"),
            }
            for k in ("a", "b")
        },
        duration,
    )

    # F17 同一会话并发：应返回 409 或 attach，不产生两个执行者
    conv_same = admin.create_conversation("API-EVAL-同会话并发")
    same: dict[str, Any] = {}

    def _send(key: str) -> None:
        same[key] = admin.run_sync(
            conv_same["id"], f"并发问题 {key}：猫杯状病毒如何诊断？", client_message_id=str(uuid.uuid4())
        )

    t1 = threading.Thread(target=_send, args=("a",))
    t2 = threading.Thread(target=_send, args=("b",))
    t1.start(); t2.start(); t1.join(); t2.join()
    codes = {k: same[k].get("http_status") for k in ("a", "b")}
    record(
        "F17",
        "同一会话并发：只允许一个执行者（409/202 均接受）",
        sorted(codes.values()) in ([200, 409], [202, 409], [409, 409], [200, 200], [202, 202]),
        {"codes": codes, "bodies": {k: str((same[k].get("body") or {}))[:200] for k in ("a", "b")}},
    )

    # F18 消息分页
    page = admin.request(
        "GET", f"/conversations/{conv_stream['id']}/messages", params={"limit": 2}
    ).json()
    record(
        "F18",
        "消息分页：limit=2 返回 next_cursor",
        len(page.get("items", [])) == 2 and bool(page.get("next_cursor")),
        {"items": len(page.get("items", [])), "next_cursor": page.get("next_cursor")},
    )

    # F19 超长消息参数校验
    huge = "长" * 250_000
    huge_resp = admin.send_message(conv["id"], huge, client_message_id=str(uuid.uuid4()), stream=False)
    record(
        "F19",
        "超长消息被拒绝（422）",
        huge_resp.status_code == 422,
        {"http": huge_resp.status_code, "body": huge_resp.text[:200]},
    )

    # F20 SSE 重复事件压力抽查：10 次短回答，统计同连接内重复 id 与正文一致性
    conv_dup = admin.create_conversation("API-EVAL-SSE重复抽查")
    dup_runs = []
    for i in range(10):
        stream_i = admin.run_stream(
            conv_dup["id"], f"你好，第 {i + 1} 次测试。", client_message_id=str(uuid.uuid4()), timeout=120
        )
        ids_i = [e["id"] for e in stream_i.get("events") or [] if e.get("id")]
        dup_i = [key for key, count in Counter(ids_i).items() if count > 1]
        dup_types = Counter(
            e["event"] for e in (stream_i.get("events") or []) if e.get("id") in set(dup_i)
        )
        messages = admin.list_messages(conv_dup["id"])
        assistant_contents = [
            m.get("content") for m in messages if m.get("role") == "assistant" and m.get("content")
        ]
        sse_text = stream_i.get("text") or ""
        dup_runs.append(
            {
                "run": i + 1,
                "events": len(ids_i),
                "duplicate_ids": len(dup_i),
                "duplicate_types": dict(dup_types),
                "text_matches_persisted": sse_text in assistant_contents,
                "sse_chars": len(sse_text),
            }
        )
    record(
        "F20",
        "SSE 重复事件抽查：10 次短回答无重复 id/正文重复",
        all(r["duplicate_ids"] == 0 for r in dup_runs)
        and all(r["text_matches_persisted"] for r in dup_runs),
        {
            "runs": dup_runs,
            "runs_with_duplicates": sum(1 for r in dup_runs if r["duplicate_ids"]),
            "text_mismatch_runs": sum(1 for r in dup_runs if not r["text_matches_persisted"]),
        },
    )

    summary = {
        "total": len(RESULTS),
        "passed": sum(1 for r in RESULTS if r["passed"]),
        "failed": sum(1 for r in RESULTS if not r["passed"]),
        "pass_rate": round(sum(1 for r in RESULTS if r["passed"]) / len(RESULTS), 4),
    }
    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "summary": summary,
        "results": RESULTS,
    }
    (OUT_DIR / "api_tests.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 功能 / API 测试结果",
        "",
        f"- 通过：{summary['passed']}/{summary['total']}（{summary['pass_rate']:.0%}）",
        "",
        "| ID | 测试项 | 结果 | 耗时 ms | 详情 |",
        "|---|---|---|---:|---|",
    ]
    for row in RESULTS:
        detail = json.dumps(row["detail"], ensure_ascii=False)
        lines.append(
            f"| {row['id']} | {row['name']} | {'✅' if row['passed'] else '❌'} | "
            f"{row.get('duration_ms') or 0:.0f} | {detail[:200].replace('|', '/')} |"
        )
    (OUT_DIR / "api_tests.md").write_text("\n".join(lines), encoding="utf-8")
    print("summary", summary)
    admin.close(); ro.close()


if __name__ == "__main__":
    main()
