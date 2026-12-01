# 切片质量与索引一致性

- 本地解析：72 文档 / 22,664 blocks / 2,909 chunks / 845,964 tokens
- token：min 50 / p50 301 / p90 517 / p99 593 / max 600
- 块类型：{'paragraph': 2293, 'table': 480, 'list': 136}
- 表格：480 个 table chunk，503 行管道表
- 空 heading_path：2；可疑 heading：9；重复 chunk：25；替换字符：3
- 标题深度分布：{1: 226, 2: 1358, 3: 921, 4: 216, 5: 90, 6: 96, 0: 2}

## 入库一致性

- 知识库：2 个，70 文档，2,895 chunks / 841,086 tokens
- 未入库文档：['一例犬骨髓炎引发骨内积气的病例报告.pdf', '犬第三眼睑恶性梭形细胞肿瘤.pdf', '猫细菌性胆囊炎的病例分析.pdf']
- 库内额外文档：['角膜疾病相关手术及操作常用器械与材料.pdf']
- 切片/Token 不一致文档：0
- 文档描述长度：min 7 / p50 135 / max 499

### 描述过短（<40 字符）

- `中国兽药典.pdf`（22 字符）：'2025 年版《中国兽药典》报批稿材料：略。'
- `肺 叶 扭 转.pdf`（7 字符）：'肺 叶 扭 转'

## 文档明细（按 chunk 数降序，前 20）

| 文档 | chunks | tokens | min | p50 | p90 | max | tables |
|---|---:|---:|---:|---:|---:|---:|---:|
| Case Reports in Veterinary Medicine - 2026 - Anderson - Cuta | 14 | 4685 | 91 | 373 | 481 | 512 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Azargoun - Gene | 19 | 6828 | 78 | 390 | 401 | 428 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Foroughi-Gilvae | 18 | 6326 | 112 | 368 | 492 | 594 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Hajipour - Hepa | 23 | 8911 | 65 | 394 | 490 | 576 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Honeckman - Eva | 22 | 8774 | 211 | 389 | 504 | 572 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Martin - Germli | 34 | 13268 | 95 | 399 | 432 | 593 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Nozari - Bilate | 15 | 4717 | 71 | 373 | 531 | 599 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Patil - Cardiac | 26 | 8195 | 51 | 375 | 477 | 553 | 1 |
| Case Reports in Veterinary Medicine - 2026 - Sandrini - Fata | 18 | 5932 | 130 | 363 | 405 | 448 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Silva - Severe  | 18 | 6804 | 73 | 396 | 479 | 594 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Soares - Cyclos | 24 | 8672 | 55 | 393 | 490 | 568 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Suga - Corneal  | 22 | 8138 | 64 | 394 | 451 | 525 | 0 |
| Case Reports in Veterinary Medicine - 2026 - Valeri - Prenat | 12 | 4662 | 301 | 373 | 468 | 567 | 0 |
| lobprise-et-al-2025-2025-felinevma-feline-oral-health-and-de | 83 | 30586 | 93 | 385 | 524 | 590 | 1 |
| WSAVA 犬猫生殖管理指南.pdf | 472 | 178998 | 59 | 385 | 545 | 600 | 30 |
| 一例中药治疗犬后肢轻瘫的病例报告.pdf | 8 | 2482 | 77 | 370 | 479 | 581 | 1 |
| 一例整合医学治疗犬特发癫痫并发四肢瘫痪病例.pdf | 31 | 8766 | 63 | 249 | 442 | 584 | 6 |
| 一例犬先天性三尖瓣狭窄病例报告.pdf | 11 | 3282 | 118 | 347 | 376 | 377 | 0 |
| 一例犬免疫介导性溶血性贫血 (IMHA) 病例报告.pdf | 16 | 4363 | 70 | 245 | 520 | 552 | 3 |
| 一例犬免疫性血小板减少症的病理分析报告.pdf | 17 | 2967 | 51 | 142 | 284 | 438 | 2 |