# API 修复性复测

- 通过：2/4

| ID | 用例 | 结果 | 详情 |
|---|---|---|---|
| F03 | 错误密码 401 / 无 token 401（修正测试客户端） | ✅ | {"bad_password": 401, "no_token": 401} |
| F16 | 不同会话并发均完成（修正会话隔离） | ✅ | {"codes": {"a": 200, "b": 200}, "statuses": {"a": "completed", "b": "completed"}} |
| F10 | 幂等冲突：流式/非流式均返回 409 IDEMPOTENCY_CONFLICT | ❌ | {"stream": {"http": 200, "code": null, "body": "{\"message_id\":\"daef0d3f-f537-4839-8dad-11996731730f\",\"client_message_id\":\"9bc59839-cd3a-45f0-92ac-dbfcc052b54b\",\"run_id\":\"4112f7ac-4982-5d6b-aea7-d09e2f1b44b4\",\"turn_id\":\"01a21cfe-2342-73cb-84c3-629f0"}, "sync": {"http": 500, "code": "INTERNAL", "body": "{\"error\":{\"code\":\"INTERNAL\",\"message\":\"服务内部错误\",\"user_visible\":false,\"retryable\":false,\"details\":{},\"request_id\":\"req_01a21cfe5aff70ffacdc218e9f41ee1d\"}}"}} |
| F20 | SSE 重复事件抽查：10 次短回答无重复 id / 正文一致 | ❌ | {"runs_with_duplicates": 3, "runs_text_mismatch": 0, "runs": [{"run": 1, "events": 219, "duplicate_ids": 0, "duplicate_types": {}, "seq_min": 1, "seq_max": 219, "sse_chars": 242, "sse_matches_last_assistant": true}, {"run": 2, "events": 312, "duplicate_ids": 0, "duplicate_types": {}, "seq_min": 1, "seq_max": 312, "sse_chars": 275, "sse_matches_last_assistant": true}, {"run": 3, "events": 143, "duplicate_ids": 0, "duplicate_types": {}, "seq_min": 1, "seq_max": 143, "sse_chars": 153, "sse_matches_ |