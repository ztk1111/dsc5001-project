# DSC 5001 项目 — Who Will Click? 邮件营销点击预测

Team Maple001 ｜ 课程项目仓库 ｜ 数据：[REES46 E-commerce Multichannel Direct Messaging 2021–2023](https://www.kaggle.com/datasets/mkechinov/direct-messaging)

## 项目简介

在有限联系预算下，电商营销分析师需要决定把促销邮件发给谁。本项目研究：

- **RQ1（基础预测）**：仅用 campaign 上下文特征（主题、subject 设计指标、发送日历），
  Logistic Regression 与 Random Forest 能多好地预测"促销邮件 7 天内被点击"？
  对照基线是训练集流行率的常数预测器。
- **RQ2（历史信息的增量价值）**：加入客户历史特征（前 30 天邮件数、距上封邮件天数、
  历史打开/点击次数与比率、无历史指示变量）后，相同模型与时序切分下是否提升？
- **RQ3（客户选择）**：每个 campaign 内按预测概率排序，容量取前 10% / 20% / 30%
  时，Precision@容量、Lift、Coverage 相比随机选择如何？

分析单元是 **客户 × campaign 的 bulk 促销 email**（排除 trigger 与 transactional，
重复发送按 first-send 规则去重），标签为发送后 7 天内出现首次点击。
评估采用时序分离：campaign 按首次发送排序，最早 80% 做开发集（内部 3 个扩展窗口折），
最新 20% 作为 untouched holdout，训练与评估之间保留 7 天标签成熟 gap。

## 当前状态与关键发现（Week 1 审计结论）

对 demo（1000 万条消息）的审计已完成（`reports/audit_report.md`），要点：

1. **demo 时间覆盖不足，无法支撑 proposal 的时序设计**：demo 名义上覆盖 45 天
   （2021-04-30 ~ 06-14），但其中 **bulk email 只有 24 天（2021-05-18 ~ 06-11）、
   仅 18 个 campaign**。扣除 proposal 要求的 30 天历史构建期后所剩无几，且 18 个
   campaign 不足以做 campaign-blocked 切分与稳健的 campaign 层面汇总。
2. 因此触发 proposal 第 3 节的预案：**改用全量归档**（7.21 亿条 / 21.5 GB，
   `data.rees46.com` 直链），流式抽样固定客户群（`src/sample_full_archive.py`，
   按 client_id 哈希、与结果变量无关），目标 10–30 万条合格分析行。
   REES46 官方服务器单连接限速 ~33 KB/s，用 `scripts/parallel_download.sh`
   多连接分块下载。
3. demo 上的其他审计数字（供参考）：bulk email 283 万行；7 天点击率 2.70%
   （类别不平衡，AP 作为主指标合适）；按任意 email 口径 48% 的分析行有先前
   邮件可构建历史特征；数据尾部 15% 行的标签窗口不成熟（prepare 阶段排除）；
   campaigns 表对 bulk email 的匹配率 100%。
4. 主管线（prepare → features → split → models → evaluate）已在 demo 上
   端到端跑通（`--sample-rows --buildup-days 0` 冒烟），等全量数据到位后
   直接切换到正式口径。

## 目录结构与文件作用

```
dsc5001-project/
├── README.md                 本文件：项目说明、环境安装、复现步骤
├── environment.yml           conda 环境定义（名称 5001，Python 3.11）
├── requirements.txt          等价的 pip 依赖清单（备用）
├── .gitignore                数据/报告等不入库文件规则
├── data/
│   ├── raw/                  原始数据（Kaggle 下载解压，不入库）
│   │   ├── messages-demo.csv       1000 万条消息 demo（分析对象）
│   │   ├── campaigns.csv           campaign 元信息（主题、subject 设计指标）
│   │   ├── holidays.csv            节假日/大促日历
│   │   └── client_first_purchase_date.csv
│   ├── interim/              中间产物（prepare 阶段输出，不入库）
│   │   ├── analysis_sample.parquet 去重+打标签后的分析样本
│   │   └── bulk_events.parquet     去重前 bulk email 事件表（历史特征来源）
│   └── processed/            （预留）最终建模矩阵
├── src/                      全部源码（每步一个模块，按管线顺序执行）
│   ├── config.py             全局路径、分析口径常量、列名解析规则
│   ├── download_data.py      步骤 0：下载并解压 Kaggle 数据集（含 --full 全量）
│   ├── audit_data.py         步骤 1：数据审计（Week 1 交付）
│   ├── prepare_data.py       步骤 2：过滤 bulk email、first-send 去重、7 天标签
│   ├── sample_full_archive.py 全量归档流式抽样（demo 不足时的 proposal 预案）
│   ├── features.py           步骤 3：Set A 上下文特征 / Set B 历史特征（防泄漏）
│   ├── split.py              时序划分：30 天构建期 + 80/20 + 3 扩展折 + 7 天 gap
│   ├── models.py             常数基线、LR 管道、RF 管道（预处理仅训练折拟合）
│   ├── evaluate.py           AP/ROC-AUC/Brier、Precision@容量、Lift、Coverage
│   └── run_experiments.py    步骤 4：主驱动（调参 + RQ1/RQ2/RQ3 全流程）
├── notebooks/                （预留）探索性分析
├── docs/                     项目文档：Team-Maple001-Proposal.pdf（原始 proposal）、design_v2.md（V2 序列版设计）
├── reports/                  全部输出报告与结果表（audit/experiment/tuning 等）
└── scripts/
    └── parallel_download.sh  并行分块下载器（服务器限速时的多连接下载）
```

各源码模块的输入输出关系：

```
download_data.py → data/raw/*.csv
audit_data.py   ← data/raw/messages-demo.csv        → reports/audit_report.md
prepare_data.py ← data/raw/*.csv                    → data/interim/*.parquet
run_experiments.py（内部依次调用 features / split / models / evaluate）
                ← data/interim/*.parquet            → reports/results_*.csv + experiment_report.md
```

## 环境安装

要求：conda（Anaconda/Miniconda）。本机 pip 若遇 SSL 干扰（`SSLEOFError`），
**统一用 conda 安装包**，不要用 pip。

```bash
# 方式一：由 environment.yml 一键创建（推荐）
conda env create -f environment.yml
conda activate 5001

# 方式二：手动创建
conda create -n 5001 python=3.11
conda install -n 5001 pandas numpy scikit-learn matplotlib tqdm pyarrow tabulate pdfplumber
```

核心依赖：Python 3.11、pandas、numpy、scikit-learn、matplotlib、pyarrow（parquet）、
tabulate（markdown 表格）。

## 复现步骤

在仓库根目录、激活 5001 环境后依次执行：

```bash
# 0. 下载数据（Kaggle 公共数据集可匿名下载，约 362 MB zip / 解压后 2.2 GB）
python -m src.download_data

# 1. 数据审计：时间覆盖 / 重复客户覆盖 / 标签完整度（proposal Week 1）
python -m src.audit_data            # 全量 1000 万行
python -m src.audit_data --sample-rows 500000   # 快速冒烟（注意：抽样会低估历史可用性）

# 2. 构建分析样本：bulk email 过滤、first-send 去重、7 天点击标签
python -m src.prepare_data

# 3. 主实验：Set A/B 特征 → 时序划分 → 等预算调参 → RQ1/RQ2/RQ3
#    算法：lr（逻辑回归）/ rf（随机森林）/ hgb（梯度提升树）
python -m src.run_experiments                                # 三算法全跑（等权）
python -m src.run_experiments --algorithms hgb               # 只跑部分算法
python -m src.run_experiments --decay-half-life 90 --out-suffix _decay \
                                # 时间衰减训练权重（半衰期 90 天，应对流行率漂移），
                                # 结果文件加 _decay 后缀避免覆盖对照
python -m src.run_experiments --sample-rows 200000           # 冒烟验证流程（非正式结果）
```

### 全量归档分支（demo 覆盖不足时的正式路径）

demo 审计结论是 bulk email 仅 24 天 / 18 个 campaign，无法支撑时序设计
（见上节），因此正式实验走全量归档：

```bash
# 0a. 下载全量归档（21.5 GB）。REES46 服务器单连接 ~33KB/s，
#     用并行分块下载器（48 连接实测 ~2MB/s，约 2 小时；支持断点续传）：
./scripts/parallel_download.sh \
  "https://data.rees46.com/datasets/direct-messaging/messages.csv.gz" \
  data/raw/messages.csv.gz 48 64

# 0b. 流式抽样固定客户群（client_id 哈希 < keep-rate，与结果变量无关；
#     保留抽中客户的全部 email 记录，目标 10–30 万条分析行）：
python -m src.sample_full_archive --keep-rate 0.0015

# 之后同上，只是消息表换成抽样文件：
python -m src.audit_data --messages data/raw/full_email_sample.csv
python -m src.prepare_data --messages data/raw/full_email_sample.csv
python -m src.run_experiments
```

所有结果写入 `reports/`：

| 文件 | 内容 |
|---|---|
| `audit_report.md` / `audit_summary.json` | Week 1 数据审计结论 |
| `prepare_summary.json` | 样本构建各阶段行数与点击率 |
| `tuning_results.csv` | 等预算网格搜索的全部验证指标 |
| `results_fold_metrics.csv` | 选定超参下 3 折 + holdout 的全部指标 |
| `results_holdout_metrics.csv` | RQ1：holdout 上基线与 4 个模型×特征组合 |
| `results_rq2_paired.csv` | RQ2：Set B − Set A 的成对差（AP/Brier） |
| `results_rq3_per_campaign.csv` | RQ3：逐 campaign × 容量的选择指标 |
| `results_rq3_summary.csv` | RQ3：campaign 未加权 / 收件人加权汇总 |
| `experiment_report.md` | 汇总 markdown 报告 |

## 关键设计决策（防泄漏）

1. **Cutoff 规则**：历史特征只用该 campaign 首次发送之前的信息；历史打开/点击
   还要求事件时间本身早于 cutoff（响应晚于发送，故自动蕴含发送也早于 cutoff）。
2. **标签成熟**：`sent_at + 7 天 > 数据末尾` 的行被排除；训练折截止到评估期开始
   前 7 天，保证标签完全可观测。
3. **campaign 完整性**：同一 campaign 的所有行永远在同一侧（开发/holdout）。
4. **排除变量**：client_id、原始 campaign_id、发送后状态字段（opened/clicked/
   bounced 等时间戳与标志）、campaign 完成度统计（total_count）、创建/更新时间
   一律不作为预测变量。
5. **容量并列规则**：RQ3 分数并列时按 message_id 升序打破，保证可复现。

## 数据说明

- Kaggle 版含 1000 万条消息的 demo；全量 7.21 亿条（21.5 GB）可从 REES46 官方
  直链获取：`https://data.rees46.com/datasets/direct-messaging/messages.csv.gz`。
  按 proposal 计划，仅当审计发现 demo 历史覆盖不足时才改用全量并抽样固定客户群
  （目标 10–30 万分析行，抽样只用标识符、不用结果变量）。
- campaign 唯一键 = `campaign_type + campaign_id`（messages 表中对应
  `message_type + campaign_id`），不同类型的 campaign id 可能重复。

## 团队分工

| 成员 | UID | 职责 |
|---|---|---|
| ZHANG Tiankuo | 60300288 | 数据准备与时间特征可用性 |
| ZU Zeyuan | 60219542 | 基线与 Logistic Regression |
| MENG Quanlin | 61061314 | 历史特征与 Random Forest |
| LIU Fengqiong | 60951466 | 评估、解释与稳健性 |
| ZHOU Liangpu | 60933701 | 可复现性、集成与展示 |

## 时间线（proposal 第 7 节）

- Week 1（11.05–11.10）：审计覆盖，冻结样本、7 天标签、特征时点与时间边界 ← **当前阶段**
- Week 2（11.11–11.17）：Set A 基线 LR/RF；加入历史特征完成开发集对比
- Week 3（11.18–11.23）：容量场景与稳健性；冻结选择后评估 holdout
- Week 4（11.24–11.28）：幻灯片（≤10 页）、8 分钟录像、代码附录与提交
