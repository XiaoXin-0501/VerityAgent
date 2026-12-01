"""切片质量与索引一致性分析（只读）。

运行：

    .venv/Scripts/python tests/evaluation/analyze_quality.py

读取 tests/result-data（由 tests/parse_and_chunk.py 生成）与通过 HTTP 读取入库文档统计，
输出 artifacts/chunk_quality.json / .md。
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, ApiClient  # noqa: E402

RESULT_DIR = ROOT / "tests" / "result-data"
OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"
_WS = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"[。！；;!?？]$")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _percentile(values: list[int], ratio: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(ratio * (len(ordered) - 1)))))
    return ordered[index]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index = json.loads((RESULT_DIR / "parse_chunk_index.json").read_text(encoding="utf-8"))
    totals = index["totals"]
    docs = index["documents"]

    all_chunks: list[dict[str, Any]] = []
    per_doc: list[dict[str, Any]] = []
    table_rows = 0
    table_chunks = 0
    empty_heading_path = 0
    suspicious_heading = 0
    replacement_chars = 0
    duplicate_counter: Counter[str] = Counter()
    heading_depth: Counter[int] = Counter()
    for doc in docs:
        out_dir = Path(doc["output_dir"]) if doc.get("output_dir") else None
        chunks = _read_jsonl(out_dir / "chunks.jsonl") if out_dir else []
        for chunk in chunks:
            all_chunks.append(chunk)
            heading_path = chunk.get("heading_path") or []
            heading = (chunk.get("heading") or "").strip()
            if not heading_path:
                empty_heading_path += 1
            if "\n" in heading or re.search(r"[。！？!?；;]", heading):
                suspicious_heading += 1
            heading_depth[len(heading_path)] += 1
            content = chunk.get("text") or ""
            replacement_chars += content.count("�")
            normalized = _WS.sub("", content)
            duplicate_counter[normalized] += 1
            if chunk.get("section_type") == "table":
                table_chunks += 1
                table_rows += sum(
                    1 for line in content.splitlines() if line.strip().startswith("|")
                )
        tokens = [int(c.get("token_count") or 0) for c in chunks]
        per_doc.append(
            {
                "source": os.path.basename(doc["source"]),
                "chunks": len(chunks),
                "tokens": sum(tokens),
                "min": min(tokens) if tokens else 0,
                "p50": _percentile(tokens, 0.5),
                "p90": _percentile(tokens, 0.9),
                "max": max(tokens) if tokens else 0,
                "tables": sum(1 for c in chunks if c.get("section_type") == "table"),
            }
        )

    tokens_all = [int(c.get("token_count") or 0) for c in all_chunks]
    duplicate_chunks = sum(count - 1 for count in duplicate_counter.values() if count > 1)
    section_types = Counter(c.get("section_type") or "unknown" for c in all_chunks)

    # 入库统计 + 逐文档切片一致性
    client = ApiClient()
    kbs = client.request("GET", "/knowledge-bases").json()["items"]
    kb_docs: list[dict[str, Any]] = []
    for kb in kbs:
        kb_docs.extend(
            client.request(
                "GET", f"/knowledge-bases/{kb['id']}/documents", params={"limit": 200}
            ).json()["items"]
        )
    client.close()
    local = {os.path.basename(d["source"]): d for d in docs}
    mismatches = []
    missing_in_kb = []
    for name, doc in local.items():
        match = next((d for d in kb_docs if d["original_filename"] == name), None)
        if match is None:
            missing_in_kb.append(name)
            continue
        if int(match["chunk_count"]) != int(doc["chunks"]) or int(match["token_count"]) != int(
            doc["tokens"]
        ):
            mismatches.append(
                {
                    "name": name,
                    "local": [doc["chunks"], doc["tokens"]],
                    "kb": [match["chunk_count"], match["token_count"]],
                }
            )
    extra_in_kb = [
        d["original_filename"]
        for d in kb_docs
        if d["original_filename"] not in local
    ]
    descriptions = [d.get("description") or "" for d in kb_docs]
    short_desc = [
        {
            "name": d["original_filename"],
            "chars": len(d.get("description") or ""),
            "description": d.get("description"),
        }
        for d in kb_docs
        if len(d.get("description") or "") < 40
    ]

    output = {
        "totals": totals,
        "chunk_count": len(all_chunks),
        "token_stats": {
            "min": min(tokens_all) if tokens_all else 0,
            "p50": _percentile(tokens_all, 0.5),
            "p90": _percentile(tokens_all, 0.9),
            "p99": _percentile(tokens_all, 0.99),
            "max": max(tokens_all) if tokens_all else 0,
            "mean": round(statistics.fmean(tokens_all), 1) if tokens_all else 0,
        },
        "section_types": dict(section_types),
        "table_chunks": table_chunks,
        "table_rows": table_rows,
        "empty_heading_path": empty_heading_path,
        "suspicious_heading": suspicious_heading,
        "replacement_chars": replacement_chars,
        "duplicate_chunks": duplicate_chunks,
        "heading_depth": dict(heading_depth),
        "per_doc": sorted(per_doc, key=lambda x: -x["chunks"]),
        "kb": {
            "kb_count": len(kbs),
            "doc_count": len(kb_docs),
            "chunk_total": sum(int(d["chunk_count"]) for d in kb_docs),
            "token_total": sum(int(d["token_count"]) for d in kb_docs),
            "all_completed": all(d["status"] == "completed" for d in kb_docs),
            "local_doc_count": len(local),
            "missing_in_kb": sorted(missing_in_kb),
            "extra_in_kb": sorted(extra_in_kb),
            "chunk_token_mismatches": mismatches,
            "description_stats": {
                "min": min(len(x) for x in descriptions) if descriptions else 0,
                "p50": _percentile([len(x) for x in descriptions], 0.5),
                "max": max(len(x) for x in descriptions) if descriptions else 0,
                "short_lt40": short_desc,
            },
        },
    }
    (OUT_DIR / "chunk_quality.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 切片质量与索引一致性",
        "",
        f"- 本地解析：{totals['documents']} 文档 / {totals['blocks']:,} blocks / {totals['chunks']:,} chunks / {totals['tokens']:,} tokens",
        f"- token：min {output['token_stats']['min']} / p50 {output['token_stats']['p50']} / "
        f"p90 {output['token_stats']['p90']} / p99 {output['token_stats']['p99']} / max {output['token_stats']['max']}",
        f"- 块类型：{output['section_types']}",
        f"- 表格：{table_chunks} 个 table chunk，{table_rows:,} 行管道表",
        f"- 空 heading_path：{empty_heading_path}；可疑 heading：{suspicious_heading}；重复 chunk：{duplicate_chunks}；替换字符：{replacement_chars}",
        f"- 标题深度分布：{output['heading_depth']}",
        "",
        "## 入库一致性",
        "",
        f"- 知识库：{output['kb']['kb_count']} 个，{output['kb']['doc_count']} 文档，"
        f"{output['kb']['chunk_total']:,} chunks / {output['kb']['token_total']:,} tokens",
        f"- 未入库文档：{output['kb']['missing_in_kb']}",
        f"- 库内额外文档：{output['kb']['extra_in_kb']}",
        f"- 切片/Token 不一致文档：{len(mismatches)}",
        f"- 文档描述长度：min {output['kb']['description_stats']['min']} / "
        f"p50 {output['kb']['description_stats']['p50']} / max {output['kb']['description_stats']['max']}",
        "",
        "### 描述过短（<40 字符）",
        "",
    ]
    for item in short_desc:
        lines.append(f"- `{item['name']}`（{item['chars']} 字符）：{item['description']!r}")
    lines += [
        "",
        "## 文档明细（按 chunk 数降序，前 20）",
        "",
        "| 文档 | chunks | tokens | min | p50 | p90 | max | tables |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_doc[:20]:
        lines.append(
            f"| {row['source'][:60]} | {row['chunks']} | {row['tokens']} | {row['min']} | "
            f"{row['p50']} | {row['p90']} | {row['max']} | {row['tables']} |"
        )
    (OUT_DIR / "chunk_quality.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved", OUT_DIR / "chunk_quality.json")


if __name__ == "__main__":
    main()
