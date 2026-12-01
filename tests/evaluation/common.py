"""评估脚本公共装配：API 客户端 + 直连 Retriever + 指标计算。

脚本直接读取仓库根 ``.env`` 与 ``verity-agent/config``，不需要把项目安装成包。
在 Windows 下必须先设置 Selector 事件循环，否则 psycopg 异步连接不可用。
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verity-agent"))

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import httpx  # noqa: E402

from config import settings  # noqa: E402

API_BASE = os.environ.get("EVAL_API_BASE", "http://127.0.0.1:8000/api/v1")
ADMIN_USER = os.environ.get("EVAL_USER", "xiaoxin")
ADMIN_PASSWORD = os.environ.get("EVAL_PASSWORD", "123456")
RO_USER = os.environ.get("EVAL_RO_USER", "xiaobai")
RO_PASSWORD = os.environ.get("EVAL_RO_PASSWORD", "123456")


class ApiClient:
    """同步 httpx 客户端；SSE 用流式读取。"""

    def __init__(self, username: str = ADMIN_USER, password: str = ADMIN_PASSWORD) -> None:
        self.http = httpx.Client(
            base_url=API_BASE,
            timeout=httpx.Timeout(300.0, connect=10.0),
        )
        self.token = ""
        self.user: dict[str, Any] = {}
        self.login(username, password)

    def login(self, username: str, password: str) -> None:
        r = self.http.post(
            "/auth/login", json={"username": username, "password": password}
        )
        r.raise_for_status()
        data = r.json()
        self.token = data["access_token"]
        self.user = data.get("user", {})
        self.http.headers["Authorization"] = f"Bearer {self.token}"

    def close(self) -> None:
        self.http.close()

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        return self.http.request(method, path, **kwargs)

    # -------- 会话 --------
    def create_conversation(self, title: str = "") -> dict[str, Any]:
        r = self.request("POST", "/conversations", json={"title": title})
        r.raise_for_status()
        return r.json()

    def list_messages(
        self, conversation_id: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        r = self.request(
            "GET", f"/conversations/{conversation_id}/messages", params={"limit": limit}
        )
        r.raise_for_status()
        return r.json()["items"]

    def send_message(
        self,
        conversation_id: str,
        content: str,
        *,
        client_message_id: str,
        stream: bool = False,
        **extra: Any,
    ) -> httpx.Response:
        body = {
            "client_message_id": client_message_id,
            "content": content,
            "stream": stream,
            **extra,
        }
        return self.request(
            "POST", f"/conversations/{conversation_id}/messages", json=body
        )

    def run_stream(
        self,
        conversation_id: str,
        content: str,
        *,
        client_message_id: str,
        timeout: float = 300.0,
        last_event_id: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """发送流式消息并消费 SSE，返回事件与统计。"""
        started = time.perf_counter()
        r = self.send_message(
            conversation_id,
            content,
            client_message_id=client_message_id,
            stream=True,
            **extra,
        )
        handle = r.json()
        if r.status_code not in (200, 202):
            return {
                "handle": handle,
                "http_status": r.status_code,
                "events": [],
                "event_types": [],
                "text": "",
                "thinking": "",
                "final_event": None,
                "duration_ms": 0,
                "error": handle,
            }
        events: list[dict[str, Any]] = []
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        first_delta_at: float | None = None
        headers = {"Accept": "text/event-stream"}
        if last_event_id:
            headers["Last-Event-ID"] = last_event_id
        with self.http.stream(
            "GET", f"/runs/{handle['run_id']}/events", headers=headers, timeout=timeout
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
                            data = json.loads(raw) if raw else {}
                        except json.JSONDecodeError:
                            data = {"raw": raw}
                        # SSE 信封本身是 {seq, event_type, run_id, data:{...}}；
                        # 业务字段在嵌套 data 里，事件名以信封 event_type 为准。
                        envelope = data if isinstance(data, dict) else {}
                        event_name = event_type or str(envelope.get("event_type") or "")
                        payload = envelope.get("data") if isinstance(envelope.get("data"), dict) else {}
                        events.append(
                            {"id": event_id, "event": event_name, "data": payload, "envelope": envelope}
                        )
                        if event_name == "assistant.delta":
                            if first_delta_at is None:
                                first_delta_at = time.perf_counter()
                            channel = payload.get("channel", "text")
                            if channel == "thinking":
                                thinking_parts.append(str(payload.get("text", "")))
                            else:
                                text_parts.append(str(payload.get("text", "")))
                        event_type, data_buf, event_id = "", [], ""
        finished_at = time.perf_counter()
        duration = (finished_at - started) * 1000
        ttft_ms = round((first_delta_at - started) * 1000, 1) if first_delta_at else None
        final = next(
            (
                e
                for e in reversed(events)
                if e["event"] in {"run.completed", "run.failed", "run.cancelled"}
            ),
            None,
        )
        return {
            "handle": handle,
            "http_status": r.status_code,
            "events": events,
            "event_types": [e["event"] for e in events],
            "text": "".join(text_parts),
            "thinking": "".join(thinking_parts),
            "final_event": final,
            "duration_ms": round(duration, 1),
            "ttft_ms": ttft_ms,
            "last_event_id": events[-1]["id"] if events else None,
        }

    def run_sync(
        self,
        conversation_id: str,
        content: str,
        *,
        client_message_id: str,
        **extra: Any,
    ) -> dict[str, Any]:
        """非流式发送，直接返回 AgentResult。"""
        started = time.perf_counter()
        r = self.send_message(
            conversation_id,
            content,
            client_message_id=client_message_id,
            stream=False,
            **extra,
        )
        duration = (time.perf_counter() - started) * 1000
        try:
            body = r.json()
        except Exception:  # noqa: BLE001 - 错误响应可能不是 JSON
            body = {"raw": r.text}
        return {"http_status": r.status_code, "body": body, "duration_ms": round(duration, 1)}

    def tool_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        return [
            m for m in self.list_messages(conversation_id) if m.get("role") == "tool"
        ]

    def wait_run(self, run_id: str, timeout: float = 300.0) -> dict[str, Any]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self.request("GET", f"/runs/{run_id}")
            if r.status_code == 200:
                data = r.json()
                if data.get("status") in {
                    "completed",
                    "failed",
                    "cancelled",
                    "expired",
                }:
                    return data
            time.sleep(0.5)
        return {"status": "timeout", "run_id": run_id}


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(ratio * (len(ordered) - 1)))))
    return ordered[idx]


def summarize_latency(values: list[float]) -> dict[str, float]:
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 1) if values else 0.0,
        "p50": round(percentile(values, 0.50), 1),
        "p90": round(percentile(values, 0.90), 1),
        "p95": round(percentile(values, 0.95), 1),
        "max": round(max(values), 1) if values else 0.0,
    }


# ---------------- 直连 Retriever ----------------


async def build_eval_retriever():
    """按 api/lifespan.py 的同一装配路径构造 Retriever。"""
    from api.lifespan import _load_domain_profile_by_name
    from provider.factory import build_registry
    from rag.bootstrap import build_default_retriever
    from store.neo4j import init_neo4j
    from store.pg import init_pg
    from store.redis import init_redis
    from store.weaviate import init_weaviate
    from utils.tokens import configure_tokenizer

    configure_tokenizer(settings.llm.tokenizer.encoding)
    await init_pg()
    await init_redis()
    await init_weaviate()
    await init_neo4j()
    registry = build_registry(settings.models)
    await registry.init_all()
    cfg = settings.rag
    retriever = await build_default_retriever(
        cfg.retriever,
        embedding_model=registry.get_model_by_id(cfg.indexer.embedding_model_id),
        rerank_model=(
            registry.get_model_by_id(cfg.retriever.rerank_model_id)
            if cfg.retriever.rerank_enabled and cfg.retriever.rerank_model_id
            else None
        ),
        domain_profile=_load_domain_profile_by_name(cfg.indexer.domain_profile),
        embedding_dimensions=cfg.indexer.embedding_dimensions,
        embedding_version=cfg.indexer.embedding_version,
        entity_blacklist=cfg.indexer.graph_noise_terms,
        max_query_chars=cfg.max_query_chars,
        domain_profile_resolver=_load_domain_profile_by_name,
        event_sink=None,
    )
    return retriever


async def eval_users_and_kbs():
    """返回 admin 用户、权限码与可读知识库。"""
    from store.pg.repositories import (
        KnowledgeBaseRepository,
        PermissionRepository,
        UserRepository,
    )

    user = await UserRepository().get_by_username(ADMIN_USER)
    if user is None:
        raise RuntimeError(f"用户 {ADMIN_USER} 不存在")
    permissions = await PermissionRepository().list_codes_for_user(user.id)
    kbs = await KnowledgeBaseRepository().list_accessible(user.id)
    return user, frozenset(permissions), kbs


async def load_doc_name_map() -> dict[str, str]:
    """doc_id -> 文档文件名；用于把检索结果映射到 ground truth。"""
    from store.pg.models.enums import DocumentStatus
    from store.pg.repositories import DocumentRepository, KnowledgeBaseRepository

    kbs = await KnowledgeBaseRepository().list()
    mapping: dict[str, str] = {}
    docs = DocumentRepository()
    for kb in kbs:
        offset = 0
        while True:
            page = await docs.list_by_kb(
                kb.id, status=DocumentStatus.COMPLETED, limit=200, offset=offset
            )
            for d in page:
                mapping[str(d.id)] = d.original_filename
            if len(page) < 200:
                break
            offset += 200
    return mapping
