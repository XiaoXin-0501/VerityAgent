# Flow 日志汇总（评估 run）

- flow：`D:\verityAgent日志\flow.jsonl.1`
- run 数：24，completed：24
- LLM 调用：65 次（平均 2.71/run）
- 工具调用：54 次（平均 2.25/run）
- 工具分布：{'search_kb': 47, 'resolve_chunk_conflict': 7}
- provider 输入 token：313,816；缓存命中 token：215,680；缓存比例 68.7%
- LLM 单次延迟 p50/p95：1767/9872 ms

| 用例 | 状态 | run 时长 ms | LLM 次数 | 工具次数 | 工具 | 输入 token | 缓存 token | 缓存比 |
|---|---|---:|---:|---:|---|---:|---:|---:|
| AQ01 | completed | 5239 | 2 | 1 | search_kb×1 | 9142 | 5888 | 56% |
| AQ02 | completed | 5374 | 2 | 1 | search_kb×1 | 8650 | 5888 | 60% |
| AQ03 | completed | 10479 | 2 | 2 | search_kb×2 | 10762 | 5888 | 46% |
| AQ04 | completed | 12533 | 3 | 2 | search_kb×1, resolve_chunk_conflict×1 | 15811 | 11648 | 71% |
| AQ05 | completed | 8075 | 2 | 1 | search_kb×1 | 9154 | 5888 | 56% |
| AQ06 | completed | 16323 | 4 | 3 | search_kb×3 | 21580 | 17280 | 79% |
| AQ07 | completed | 12763 | 3 | 3 | search_kb×2, resolve_chunk_conflict×1 | 17663 | 12672 | 69% |
| AQ08 | completed | 23039 | 4 | 5 | search_kb×5 | 26267 | 20224 | 76% |
| AQ09 | completed | 15561 | 3 | 2 | search_kb×1, resolve_chunk_conflict×1 | 15700 | 11520 | 71% |
| AQ10 | completed | 6949 | 2 | 1 | search_kb×1 | 9974 | 6016 | 51% |
| AQ11 | completed | 15916 | 3 | 3 | search_kb×3 | 16113 | 11776 | 70% |
| AQ12 | completed | 6456 | 2 | 2 | search_kb×2 | 10555 | 6016 | 47% |
| AQ13 | completed | 7216 | 2 | 1 | search_kb×1 | 10676 | 6016 | 47% |
| AQ14 | completed | 18431 | 3 | 3 | search_kb×3 | 19308 | 12928 | 64% |
| AQ15 | completed | 14420 | 3 | 3 | search_kb×1, resolve_chunk_conflict×2 | 16492 | 12032 | 70% |
| AQ16 | completed | 3686 | 1 | 0 | - | 2033 | 1408 | 69% |
| AQ17 | completed | 2609 | 1 | 0 | - | 4414 | 3456 | 67% |
| AQ18 | completed | 2910 | 1 | 0 | - | 4406 | 3456 | 67% |
| AQ19 | completed | 11088 | 4 | 5 | search_kb×5 | 25856 | 19456 | 74% |
| AQ20 | completed | 14975 | 6 | 5 | search_kb×5 | 41447 | 31488 | 83% |
| AQ21 | completed | 16934 | 3 | 3 | search_kb×2, resolve_chunk_conflict×1 | 18603 | 13184 | 68% |
| AQ22 | completed | 16266 | 2 | 2 | search_kb×2 | 9975 | 6144 | 52% |
| AQ23 | completed | 18489 | 4 | 3 | search_kb×3 | 27032 | 19968 | 72% |
| AQ24 | completed | 14543 | 3 | 3 | search_kb×2, resolve_chunk_conflict×1 | 16721 | 12032 | 69% |

## 多轮会话（按 conversation 汇总）

| 会话 | run 数 | completed | LLM 调用 | 工具调用 | 工具分布 | 输入 token | 缓存 token |
|---|---:|---:|---:|---:|---|---:|---:|
| MT01 | 2 | 2 | 5 | 4 | search_kb×3, get_tool_result×1 | 32108 | 20480 |
| MT02 | 3 | 3 | 10 | 12 | search_kb×8, get_tool_result×4 | 86877 | 47104 |
| MT03 | 3 | 3 | 6 | 5 | search_kb×3, get_tool_result×2 | 43659 | 25472 |