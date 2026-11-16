# Campaign 画像：容易被点击的邮件有什么共同特征？
生成时间: 2026-11-16 15:26；campaign 总数 401（聚类分析保留发送量 ≥1000 行的 167 个）

## 1. 点击差异发生在哪一层？

- campaign 层点击率范围 0.00% ~ 20.00%（中位 1.09%）
- 行级标签方差中 **campaign 之间占 1.2%**，campaign 内部占 98.8%

## 2. 各 topic 的加权点击率

| camp_topic       |    n_emails |   n_campaigns |   click_rate |
|:-----------------|------------:|--------------:|-------------:|
| event            |     60.0000 |       10.0000 |       0.0167 |
| sale out         | 588854.0000 |      362.0000 |       0.0114 |
| welcome campaign |   4776.0000 |       21.0000 |       0.0017 |

## 3. 设计指标的加权点击率对比

| indicator                    | value   |   n_emails |   n_campaigns |   click_rate |
|:-----------------------------|:--------|-----------:|--------------:|-------------:|
| subject_with_personalization | True    |      22045 |            13 |       0.0111 |
| subject_with_personalization | False   |     573201 |           388 |       0.0113 |
| subject_with_deadline        | True    |      46932 |            29 |       0.0098 |
| subject_with_deadline        | False   |     548314 |           372 |       0.0115 |
| subject_with_emoji           | True    |     588041 |           399 |       0.0114 |
| subject_with_emoji           | False   |       7205 |             2 |       0.0026 |
| subject_with_bonuses         | True    |        178 |             1 |       0.0112 |
| subject_with_bonuses         | False   |     595068 |           400 |       0.0113 |
| subject_with_discount        | True    |      74161 |            41 |       0.0111 |
| subject_with_discount        | False   |     521085 |           360 |       0.0114 |
| subject_with_saleout         | True    |      28445 |            18 |       0.0104 |
| subject_with_saleout         | False   |     566801 |           383 |       0.0114 |
| ab_test                      | True    |       2773 |             8 |       0.0144 |
| ab_test                      | False   |     592473 |           393 |       0.0113 |
| warmup_mode                  | True    |      14434 |            26 |       0.0116 |
| warmup_mode                  | False   |     580812 |           375 |       0.0113 |

## 4. 元数据编码 + 无监督聚类

- 编码：topic one-hot + 8 项设计指标 + 标题长度 + 发送日历，标准化；
- KMeans 按 silhouette 选 k，最优 **k=2** (silhouette=0.781)；
- 簇间点击率差异 Kruskal-Wallis 检验 **p=0.141**；
- 各簇加权点击率: C0=1.03%, C1=0.29%

图: figures/pca_scatter.png（元数据空间 PCA 投影，颜色=点击率）、figures/cluster_rates.png（各簇点击率）、figures/topic_rates.png（topic 点击率）

## 5. 解读（重要）

1. **聚类找到的 k=2 是假结构**：簇1 只含 1 个 campaign（1,031 行、topic 缺失的离群点），高 silhouette 由单点离群造成；剔除该点后元数据空间没有可分的点击率结构，Kruskal-Wallis 检验也不显著。
2. **设计指标全线无差别**：标题是否含个性化/限时/emoji/折扣/清仓等，加权点击率一律落在 0.98%~1.16%（emoji=False 的 0.26% 只来自 2 个 campaign、7 千封，无统计意义）。
3. **唯一成型的模式是 topic=welcome campaign**：加权点击率 0.17% vs 主体 sale out 的 1.14%（约 1/7；4,776 封/21 个 campaign）。但这更可能是「新客户无历史」的体现（welcome 邮件恰恰发给新客户），与主实验 RQ2 的结论自洽，而非邮件内容本身的效应。
4. **头条数字是方差分解**：campaign 之间只解释行级点击差异的 1.2%——98.8% 的差异发生在同一场 campaign 内部（取决于发给谁，而不是发什么邮件）。
5. 局限：本数据集没有标题/正文原文，真正的文本 embedding + 聚类在此数据上无法进行；以上结论针对元数据空间。且 362/401 的 campaign 是 sale out 大促、99% 标题带 emoji——campaign 同质化严重，元数据本身缺乏区分度，这也是主实验 Set A（上下文特征）无预测力的直接原因。