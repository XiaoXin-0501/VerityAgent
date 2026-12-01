# tests/evaluation

VerityAgent 端到端与质量评估脚本。默认**只读**知识库，不执行上传/删除/重建；Agent/记忆/压缩脚本会创建测试会话并使用真实模型，产生 token 成本。

## 脚本

| 脚本 | 作用 | 成本 |
|---|---|---|
| `run_retrieval_eval.py` | 复用生产 Retriever，39 query × 冷/热两次，输出 Hit@k/MRR/关键词/引用/延迟 | embedding + rerank |
| `run_agent_eval.py` | 24 单轮 + 3 多轮 + 1 长上下文，SSE + 真实 LLM | LLM |
| `run_memory_eval.py` | 10 轮真实对话、长期记忆、跨会话回忆 | LLM |
| `run_compression_eval.py` | 在 10 轮基础上追加 8 轮长回答，触发摘要压缩 | LLM |
| `run_long_chat_eval.py` | 20 轮单会话长对话：TTFT、延迟、token、缓存、压缩、工具 | LLM |
| `run_cache_eval.py` | LLM 前缀缓存：新会话/同会话/多步/不同模型/不同画像 | LLM |
| `run_load_eval.py` | 只读 API 吞吐 + Agent 2/4/8 并发压测 | LLM + 压测 |
| `run_graph_eval.py` | Neo4j next-hop + Retriever GRAPH 阶段 | 无 LLM（除 retriever embedding/rerank） |
| `run_graph_only_cases.py` | graph-only 用例（当前 ChunkRef 直取实现） | 无 LLM（除 retriever embedding/rerank） |
| `run_api_tests.py` | F01–F20 功能/SSE/权限/幂等/取消/并发 | LLM |
| `run_api_fix_check.py` | F03/F16/F10/F20 修复性复测 | LLM |
| `run_security_eval.py` | 越权、JWT、提示词注入、删除保护 | 1 次 LLM |
| `analyze_quality.py` | 切片质量与入库一致性（读 result-data + API） | 无 |
| `analyze_flow.py` | flow.jsonl 的 LLM/工具/token/缓存统计 | 无 |
| `make_review.py` | 生成 Agent 回答人工复核材料 | 无 |
| `ui_e2e.cjs` | 真实 Edge 登录/对话/知识库页 | LLM |

## 运行

```bash
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_retrieval_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_agent_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_memory_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_compression_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_long_chat_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_cache_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_load_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_graph_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_graph_only_cases.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_security_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_api_tests.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_api_fix_check.py
```

## 数据与产物

- `datasets/retrieval_queries.json`：检索 ground truth（expected_docs + expected_keywords）。
- `datasets/agent_cases.json`：Agent 单轮/多轮/长上下文用例与自动关键词。
- `artifacts/`：全部 JSON/Markdown 结果、Agent 复核材料、人工评分、前端截图。
- `artifacts/retrieval_eval.md`、`agent_eval.md`、`memory_eval.md`、`compression_eval.md`、`api_tests.md`、`api_fix_check.md`、`security_eval.md`、`graph_eval.md`、`graph_only_report.md`、`chunk_quality.md`、`flow_summary.md`、`long_chat_eval.md`、`cache_eval.md`、`load_eval.md` 可直接阅读。

## 注意

- 需要根目录 `.env` 中的真实基础设施与模型密钥；脚本自行读取 `verity-agent` 源码。
- `run_memory_eval.py` / `run_agent_eval.py` 会写入测试会话与长期记忆；正式评测建议使用独立测试用户。
- `ui_e2e.cjs` 需要本机 Edge 与 `playwright-core`，通过 `PLAYWRIGHT_CORE` 指向其安装目录。
