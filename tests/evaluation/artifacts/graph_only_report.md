# graph-only 专项分析（当前实现）

> 当前实现：图召回从「next-hop 实体名 → BM25+向量再次召回」改为「next-hop 关系证据 chunk_id 直取 + Weaviate 按 id 补水」。

## 1. 当前实现

| 项 | 实现 |
|---|---|
| 图查询返回 | next-hop 关系的证据 `chunk_id/doc_id` |
| 候选来源 | `(seed)-rel-(next-hop)-MENTIONED_IN->ChunkRef-EVIDENCE_FOR->rel` |
| 正文来源 | 按 chunk_id 到 Weaviate `by_id` 批量补水，不做 BM25/向量召回 |
| 图候选量（4 个诊断 seed） | 恩诺 12 / 巨食管 8 / 犬瘟热 23 / 马罗 6 |
| 图阶段耗时 | **17–45 ms** |
| 去重/排序 | 同一 chunk 取最高 evidence；按 evidence 降序、next-hop、chunk_id 稳定排序；总量上限 `max(10, max_next_hops*8)` |

## 2. 39 query 检索指标（当前实现）

| 指标 | 值 |
|---|---:|
| Hit@1 | **92.31%** |
| Hit@3 | **97.44%** |
| Hit@6 | **100.00%** |
| MRR@6 | **0.9453** |
| 关键词覆盖率 | **93.80%** |
| 全关键词命中 | **84.62%** |
| 含图召回片段的 query | 1/39 |
| 冷启动 p50 / p95 | 763.9 / 2,277.0 ms |

> 图证据 chunk 通常与 base top-k 重叠，因此 graph-only 计数不高；它们主要作为“证据支持”参与融合，而不是大量新增片段。

## 3. 图阶段与 graph-only（5 个 seed）

| seed | 图阶段候选数 | 图阶段耗时 | 最终 graph-only |
|---|---:|---:|---:|
| 恩诺沙星 | 12 | 18 ms | 0 |
| 马罗匹坦 | 6 | 17 ms | 0 |
| 巨食管症 | 8 | 20 ms | 1 |
| 犬细小病毒病 | 35 | 45 ms | 1 |
| 犬瘟热 | 23 | 44 ms | 1 |

## 4. 生产默认配置下的 graph-only 用例（16 条）

当前实现命中 **3/16**：

| 查询 | graph-only 最终片段 |
|---|---|
| 犬瘟热怎么检测？ | rank2：`猫狗疫苗接种指南 / 血清学或“滴度”检测…`，rerank=0.843 |
| 巨食管症会造成食道扩张吗？ | rank5：`Azargoun / 2 Case Presentation`，rerank=0.615 |
| 巨食管症会反流吗？ | rank2、rank5：`Azargoun / 标题`、`2 Case Presentation`，rerank=0.729 / 0.550 |

## 5. Agent 端到端复核（清空检索缓存后）

| 查询 | 工具结果中的 graph_recalled |
|---|---|
| 犬细小病毒病怎么预防？ | 曾出现 ✅ `猫狗疫苗接种指南 / 宠物犬核心疫苗`；不同改写/缓存下也可能为 0 |
| 犬瘟热怎么检测？ | ✅ 3 条（血清学/母源抗体检测） |
| 巨食管症会反流吗？ | ❌（Agent 改写后基础召回已覆盖） |

补充 6 条定向回归（3 graph + 3 普通）全部 completed、关键词命中；graph_recalled 是否出现对 Agent 的 query 改写和历史上下文敏感，应按实际 `search_kb` 参数统计。

## 6. 为什么 graph-only 仍不是普遍出现

1. **图证据与 base 重叠**：当前实现返回的是关系证据 chunk，通常正是 BM25/向量也能召回的核心 chunk；它们参与融合但不再算 graph-only。
2. **融合权重为 0.5**：图通道 RRF 权重低于基础两路，图证据在最终排序中通常不占优。
3. **最终 top-k 限制**：`min(request.top_k, rerank_top_k=5)`；graph-only 必须进入前 5。
4. **rerank 预留席位有限**：最多 4 个 graph-only 候选进入 rerank，且取融合尾部，不是按 rerank 分选取。
5. **next-hop 上限 5**：部分关键 next-hop（如犬瘟热的“核心疫苗”）在第 6 位，默认被截断。
6. **目标已由 base 覆盖**：如“犬瘟热和什么疫苗有关”“犬瘟热和血清学检测有什么关系”，base 已命中目标，图的贡献是支持而非新增。

## 7. 后续建议

1. 在 `expand_chunks` 返回的候选上做一次轻量相关性打分，按分数选 graph-only 席位，而不是取融合尾部。
2. 为最终 top-k 预留 1 个高置信 graph-only 席位（要求 rerank 分数达标）。
3. 把 next-hop 选择从“证据数排序”改为“query 意图/关系类型加权”，避免关键关系被 `max_next_hops=5` 截断。
4. 保留 `graph-only` 与新增 `graph-supported`（图证据且 base 也命中）两个指标，分别衡量“新增召回”和“证据支持”。
5. 为英文文档补英文别名节点；当前图节点以中文规范名为主。

## 8. 复现

```bash
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_retrieval_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_graph_eval.py
PYTHONIOENCODING=utf-8 uv run python tests/evaluation/run_graph_only_cases.py
```

当前明细：`retrieval_eval.*`、`graph_eval.*`、`graph_only_cases.json`、`graph_agent_cases_after.json`、`post_graph_regression.json`。
