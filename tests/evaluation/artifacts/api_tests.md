# 功能 / API 测试结果

- 通过：16/19（84%）

| ID | 测试项 | 结果 | 耗时 ms | 详情 |
|---|---|---|---:|---|
| F01 | 健康检查 / ready | ✅ | 42 | {"health": {"status": "ok", "name": "VerityAgent", "version": "0.1.0"}, "ready": {"ready": true, "postgres": true, "redis": true, "minio": true, "weaviate": true, "neo4j": true, "providers": 3}} |
| F02 | 管理员登录 / me | ✅ | 0 | {"status": 200, "body": {"user": {"id": "e21516af-ff6f-40af-b8cb-c630ce9e7d0e", "username": "xiaoxin", "role": "admin", "email": null}, "permissions": ["admin:kb", "admin:users", "doc:read:*", "doc:wr |
| F03 | 错误密码 401 / 无 token 401 | ❌ | 0 | {"bad_password": 401, "no_token": 200} |
| F04 | 只读用户：管理面 403、登录态可用 | ✅ | 0 | {"kb_list": 403, "me": 200} |
| F05 | 创建会话 / 会话列表 | ✅ | 0 | {"created": {"id": "6bbf96c3-9d68-44a8-9b31-c48d54a83c8a", "title": "API-EVAL-基础", "status": "active", "created_at": "2026-11-27T19:44:46.606060+08:00"}, "list_status": 200} |
| F06 | 非流式消息 200/completed | ✅ | 2357 | {"http": 200, "status": "completed", "usage": {"input_tokens": 3686, "output_tokens": 285, "total_tokens": 3971, "cached_input_tokens": 3328, "reasoning_tokens": 38, "source": "provider"}} |
| F07 | SSE 事件序列完整 / id 单调唯一 / 工具事件 | ✅ | 36991 | {"required_present": ["assistant.completed", "assistant.started", "done", "run.completed", "run.started", "turn.started"], "missing": [], "event_count": 4636, "id_unique": false, "id_monotonic": true, |
| F08 | 消息列表：不返回 system、seq 升序、round_id 分组 | ✅ | 0 | {"roles": ["user", "assistant", "tool", "tool", "assistant", "tool", "tool", "assistant", "tool", "tool", "assistant", "tool", "assistant"], "round_ids": ["01a21cd2-8831-7aa3-a3a6-b8dae653ddb5"]} |
| F09 | 幂等：运行中/完成后重复请求不重跑 | ✅ | 0 | {"first": {"http": 202, "run": "aa761b3e-0887-5250-87f5-1165c6c5d366"}, "second": {"http": 202, "run": "aa761b3e-0887-5250-87f5-1165c6c5d366", "status": "queued"}, "third": {"http": 200, "status": "co |
| F10 | 幂等冲突：同 client_message_id 不同内容 409 | ❌ | 0 | {"http": 200, "body": "{\"message_id\":\"1498b78b-93e2-4f10-b5ce-24f48d3047a3\",\"client_message_id\":\"6bf5c749-1281-4f8c-b0ff-c5aa5b6562db\",\"run_id\":\"aa761b3e-0887-5250-87f5-1165c6c5d366\",\"tur |
| F11 | 取消运行：202 且终态 cancelled，不阻塞后续 | ✅ | 2123 | {"cancel_http": 202, "run_status": "cancelled", "assistant_status": null} |
| F12 | SSE 断线重连：Last-Event-ID 续传且无回退 | ✅ | 0 | {"first_n": 5, "second_n": 4598, "last_id": "75cd847b-7e0e-5faa-b825-767e95328bd0:5", "seq_monotonic": true, "second_final": "done", "dup_ids": 0} |
| F13 | 参数校验：422 / 404 | ✅ | 0 | {"empty_content": 422, "bad_uuid": 422, "missing_conversation": 404, "unknown_run": 404} |
| F14 | 只读用户可对话并检索知识库 | ✅ | 6505 | {"http": 200, "status": "completed"} |
| F15 | 知识库管理面：文档全部 completed | ✅ | 0 | {"kb_count": 2, "doc_count": 70, "all_completed": true} |
| F16 | 不同会话并发请求均完成 | ❌ | 7632 | {"a": {"http": 200, "status": "completed"}, "b": {"http": 409, "status": null}} |
| F17 | 同一会话并发：只允许一个执行者（409/202 均接受） | ✅ | 0 | {"codes": {"a": 200, "b": 409}, "bodies": {"a": "{'message_id': 'c0b72d1f-765b-401b-8d83-f48a0739855e', 'client_message_id': 'c0f5c5f6-f14e-42a8-b441-f675956b01ab', 'run_id': 'fc65d77a-d9f6-5c1c-9ed6- |
| F18 | 消息分页：limit=2 返回 next_cursor | ✅ | 0 | {"items": 2, "next_cursor": "eyJzZXEiOjJ9"} |
| F19 | 超长消息被拒绝（422） | ✅ | 0 | {"http": 422, "body": "{\"error\":{\"code\":\"INVALID_REQUEST\",\"message\":\"请求参数校验失败\",\"user_visible\":true,\"retryable\":false,\"details\":{\"errors\":[{\"type\":\"value_error\",\"loc\":[\"body\"] |