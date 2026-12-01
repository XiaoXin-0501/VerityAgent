# 图召回专项验证

- 生成时间：2026-11-27T21:56:06+0800
- 图库：Neo4j 5.26.32；7,207 Keyword / 6,853 Relation

## 1. Neo4j next-hop（min_evidence=1）

| seed | 中文 next-hop 数 | 英文 next-hop 数 | 示例（relation → next-hop，证据数） |
|---|---:|---:|---|
| 恩诺沙星 / enrofloxacin | 15 | 0 | drug_class_of → 抗菌药 (2); used_for → 下尿路感染 (1); used_for → 呼吸道细菌感染 (1); adverse_reaction → 失明 (1) |
| 马罗匹坦 / maropitant | 15 | 0 | used_for → 呕吐 (2); used_for → 晕动病 (2); dosage_form_of → 注射液 (2); adverse_reaction → 厌食 (1) |
| 巨食管症 / megaesophagus | 15 | 0 | has_symptom → 反流 (3); causes → 弓蛔虫病 (3); diagnosed_by → 组织病理学检查 (3); has_symptom → 食管扩张 (3) |
| 犬细小病毒病 / canine parvovirus | 12 | 0 | diagnosed_by → 血清学检测 (5); prevents → 核心疫苗 (2); prevents → CPV 疫苗 (1); prevents → MLV 疫苗 (1) |
| 犬瘟热 / canine distemper | 15 | 0 | diagnosed_by → 血清学检测 (4); causes → 犬瘟热病毒 (3); causes → 犬瘟热病毒 (3); has_symptom → 体温升高 (2) |

## 2. Retriever GRAPH 阶段与最终 top-k 贡献

| seed | 输入实体数 | 图候选数 | 图阶段耗时 ms | 最终 graph-only 片段 | 告警 |
|---|---:|---:|---:|---:|---|
| 恩诺沙星 | 2 | 12 | 16 | 0 | NEIGHBOR_BUDGET_EXCEEDED |
| 马罗匹坦 | 2 | 6 | 13 | 0 | NEIGHBOR_TRUNCATED |
| 巨食管症 | 2 | 8 | 15 | 1 | NEIGHBOR_TRUNCATED |
| 犬细小病毒病 | 4 | 35 | 34 | 1 | NEIGHBOR_BUDGET_EXCEEDED |
| 犬瘟热 | 3 | 23 | 31 | 1 | NEIGHBOR_BUDGET_EXCEEDED |

## 3. 结论要点

- 图写入、实体归一、next-hop 查询与 Retriever GRAPH 阶段均可用。
- 图候选与 BM25/向量主召回高度重叠；最终 top-k 的 graph-only 片段有限，需以 precision/增益评估，而非只看候选数量。
- 图召回对“跨文档关联/别名/多跳”更有价值；单事实查询主要由 BM25+向量+rerank 决定。