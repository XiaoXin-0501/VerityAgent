"""生成 Agent 评估的人工复核材料（完整回答 + 检索片段 + 自动指标）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402

OUT_DIR = ROOT / "tests" / "evaluation" / "artifacts"


def main() -> None:
    data = json.loads((OUT_DIR / "agent_eval.json").read_text(encoding="utf-8"))
    lines = ["# Agent 回答人工复核材料", ""]
    for case in data["cases"]:
        lines += [
            f"## {case['id']} · {case.get('category')}",
            "",
            f"**问题**：{case.get('question')}",
            "",
            f"**状态**：{(case.get('run_view') or {}).get('status')}；"
            f"检索调用 {case.get('search_kb_calls')} 次；"
            f"关键词覆盖 {case.get('keyword_coverage')}；"
            f"禁用词命中 {case.get('forbidden_hits')}；"
            f"延迟 {case.get('duration_ms')} ms",
            "",
            f"**引用标记**：{case.get('citation_markers')}；工具 citations 数：{case.get('citation_count')}",
            "",
            "**回答**：",
            "",
            "```text",
            (case.get("answer") or "")[:6000],
            "```",
            "",
            "**Top 片段**：",
            "",
        ]
        for chunk in (case.get("top_chunks") or [])[:8]:
            lines.append(
                f"- {chunk.get('doc_name')} / {chunk.get('heading')} "
                f"(score={chunk.get('score')}, graph={chunk.get('graph_recalled')})"
            )
        lines += ["", "---", ""]

    lines += ["# 多轮对话", ""]
    for conv in data.get("multi_turn", []):
        lines += [f"## {conv['id']} · {conv.get('category')}", ""]
        for turn in conv.get("turns", []):
            lines += [
                f"### 第 {turn.get('index', 0) + 1} 轮：{turn.get('question')}",
                "",
                f"状态 {turn.get('status')}；延迟 {turn.get('duration_ms')} ms",
                "",
                "```text",
                (turn.get("answer") or "")[:6000],
                "```",
                "",
            ]
        lines += ["---", ""]

    long = data.get("long_context") or {}
    lines += [
        "# 长上下文",
        "",
        f"状态 {long.get('status')}；关键词覆盖 {long.get('keyword_coverage')}；"
        f"延迟 {long.get('duration_ms')} ms；答案长度 {long.get('answer_chars')}",
        "",
        "```text",
        (long.get("answer") or "")[:6000],
        "```",
    ]
    (OUT_DIR / "agent_review.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved", OUT_DIR / "agent_review.md")


if __name__ == "__main__":
    main()
