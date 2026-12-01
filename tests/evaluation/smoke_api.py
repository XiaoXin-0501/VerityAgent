"""功能烟测：认证、会话、流式/非流式、幂等、权限、SSE 重连。"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RO_USER, RO_PASSWORD, ApiClient  # noqa: E402


def show(label: str, value: object) -> None:
    print(f"\n### {label}\n{json.dumps(value, ensure_ascii=False, default=str)[:1800]}")


def main() -> None:
    admin = ApiClient()
    conv = admin.create_conversation("功能烟测")
    cid = conv["id"]
    show("conversation", conv)

    # 1) 无 RAG 寒暄
    r1 = admin.run_stream(cid, "你好", client_message_id=str(uuid.uuid4()))
    show("hello event_types", r1["event_types"])
    show("hello text", r1["text"][:300])

    # 2) 领域问题（应触发 search_kb）
    q = "猫甲亢使用甲巯咪唑的起始剂量是多少？"
    r2 = admin.run_stream(cid, q, client_message_id=str(uuid.uuid4()))
    show("domain events", {k: v for k, v in r2.items() if k in ("http_status", "duration_ms", "event_types", "text")})
    show("domain final", r2["final_event"])
    msgs = admin.list_messages(cid)
    show("message roles", [(m["role"], m["status"], (m.get("name") or ""), len(m.get("content") or "")) for m in msgs])
    tools = [m for m in msgs if m["role"] == "tool"]
    for t in tools:
        data = t.get("json") or {}
        chunks = data.get("chunks") or []
        show(
            "tool chunks",
            [
                (c.get("doc_name"), c.get("heading"), round(c.get("score") or 0, 4))
                for c in chunks[:8]
            ],
        )

    # 3) 幂等：同 client_message_id 再发一次
    cmid = str(uuid.uuid4())
    a = admin.send_message(cid, "马罗匹坦的犬用止吐剂量？", client_message_id=cmid, stream=True)
    b = admin.send_message(cid, "马罗匹坦的犬用止吐剂量？", client_message_id=cmid, stream=True)
    show("idempotent first", {"status": a.status_code, "run": a.json().get("run_id")})
    show("idempotent second", {"status": b.status_code, "run": b.json().get("run_id"), "status_field": b.json().get("status")})

    # 4) 只读用户：管理面 403，对话可用
    ro = ApiClient(RO_USER, RO_PASSWORD)
    show("ro kb list", {"status": ro.request("GET", "/knowledge-bases").status_code})
    ro_conv = ro.create_conversation("只读用户烟测")
    ro_r = ro.run_sync(ro_conv["id"], "猫核心疫苗包括哪些？", client_message_id=str(uuid.uuid4()))
    show("ro chat", {"status": ro_r["http_status"], "run_status": ro_r["body"].get("status"), "duration": ro_r["duration_ms"]})
    ro.close()
    admin.close()


if __name__ == "__main__":
    main()
