# 响应与压测

## 1. 只读 API 吞吐（无 LLM）

| 端点 | 请求数 | 并发 | 墙钟 s | RPS | p50 ms | p95 ms | p99 ms | 错误 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| health | 100 | 20 | 0.431 | 232.05 | 80.0 | 103.2 | 112.1 | 0 |
| conversations | 100 | 20 | 0.49 | 204.18 | 89.4 | 116.8 | 123.1 | 0 |


## 1b. 复用 HTTP 连接（keep-alive，更接近真实客户端）

上面的 1 节每个请求新建 `httpx.Client`，包含建连开销（p50 80–89ms）；本节复用连接，测服务端真实吞吐。

| 端点 | 请求数 | 并发 | RPS | p50 ms | p95 ms | p99 ms | 错误 |
|---|---:|---:|---:|---:|---:|---:|---:|
| health | 300 | 20 | 977.65 | 14.0 | 50.6 | 72.1 | 0 |
| conversations | 300 | 20 | 544.40 | 35.0 | 49.0 | 60.3 | 0 |
| health | 500 | 50 | 1,292.65 | 33.0 | 48.9 | 55.5 | 0 |
| conversations | 500 | 50 | 421.54 | 102.0 | 266.1 | 280.5 | 0 |

- 健康检查在 50 并发下仍 1,292 RPS、p95 < 50ms；
- 会话列表在 50 并发下 RPS 421、p95 266ms，说明数据库/序列化是主要瓶颈，但 0 错误。

## 2. Agent 并发

| 场景 | 并发 | 完成/错误 | 墙钟 s | TTFT p50/p95 | 端到端 p50/p95/p99 | 输入/输出 token | 缓存 token |
|---|---:|---|---:|---|---|---|---:|
| agent_sequential | 2 | 2/0 | 22.23 | 1488.7/1600.6 | 1645.1/22166.2/22166.2 | 41664/3525 | 29312 |
| agent_concurrent_4_heavy | 4 | 4/0 | 42.62 | 1882.0/1951.9 | 40998.7/42544.4/42544.4 | 148570/22595 | 102528 |
| agent_concurrent_8_mixed | 8 | 8/0 | 39.73 | 1923.8/2313.7 | 21687.5/39678.8/39678.8 | 178999/19745 | 122880 |

## 3. 逐请求

| 场景 | 类型 | 状态 | TTFT ms | 总 ms | 输入 | 缓存 | search_kb | 错误 |
|---|---|---|---:|---:|---:|---:|---:|---|
| agent_sequential | heavy | completed | 1488.7 | 22166.2 | 36476 | 25728 | 5 |  |
| agent_sequential | light | completed | 1600.6 | 1645.1 | 5188 | 3584 | 0 |  |
| agent_concurrent_4_heavy | heavy | completed | 1441.7 | 42544.4 | 51292 | 36864 | 5 |  |
| agent_concurrent_4_heavy | heavy | completed | 1696.3 | 40998.7 | 37642 | 26624 | 4 |  |
| agent_concurrent_4_heavy | heavy | completed | 1882.0 | 39527.8 | 34280 | 24320 | 6 |  |
| agent_concurrent_4_heavy | heavy | completed | 1951.9 | 35006.9 | 25356 | 14720 | 5 |  |
| agent_concurrent_8_mixed | heavy | completed | 2033.7 | 39640.9 | 58104 | 41344 | 5 |  |
| agent_concurrent_8_mixed | heavy | completed | 2090.7 | 21687.5 | 23749 | 14080 | 5 |  |
| agent_concurrent_8_mixed | heavy | completed | 1692.2 | 39678.8 | 52209 | 37632 | 6 |  |
| agent_concurrent_8_mixed | heavy | completed | 2313.7 | 24469.9 | 24571 | 15488 | 7 |  |
| agent_concurrent_8_mixed | light | completed | 1378.1 | 1615.4 | 4987 | 3584 | 0 |  |
| agent_concurrent_8_mixed | light | completed | 1587.2 | 1646.2 | 5101 | 3584 | 0 |  |
| agent_concurrent_8_mixed | light | completed | 1923.8 | 2111.4 | 5126 | 3584 | 0 |  |
| agent_concurrent_8_mixed | light | completed | 1220.8 | 1264.5 | 5152 | 3584 | 0 |  |