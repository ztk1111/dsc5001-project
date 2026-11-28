# Who Will Click? 用客户历史改善促销邮件选人

[English README](README.md)

DSC 5001 课程项目 · Team Maple001

如果每场促销活动只能联系一部分客户，应该优先联系谁？本项目用 REES46 的邮件记录预测**首次发送后的 7 天内是否出现点击**，再模拟每场活动只选择 10%、20% 或 30% 的已发送收件人。

## 两个版本，一条主线

| 版本 | 问题 | 留出集结果 |
|---|---|---|
| **V1：历史值得用吗？** | 对同一模型比较活动上下文（Set A）和上下文加客户历史（Set B） | 随机森林的平均精确率（AP）从 0.0067 升至 0.0890。10% 容量下，RF-B 选中 707 次已观测点击；随机选择期望约 123 次。 |
| **V2：历史要用得多复杂？** | 比较平滑历史点击率（Rule）、事件池化（Pool）和门控循环单元（GRU） | GRU 的整体 AP 高于 Pool（0.1037 对 0.0943），但在三个容量下，两者的活动等权精度差区间都跨零。 |

V1 支持使用客户历史；V2 尚不足以说明序列模型能稳定改善固定预算下的选人。这里统计的是**在原本已收到邮件的人群中找回的已观测点击**，不是新增点击、退订变化或营收影响。

- [提交报告：方法、图表与解释边界](reports/submission_report.md)
- [原始 proposal](docs/Team-Maple001-Proposal.pdf) · [V2 设计](docs/design_v2.md) · [代码附录](CODE_APPENDIX.md)

## 数据与评估

数据来源：[REES46 Direct Messaging](https://rees46.com/en/datasets)（[Kaggle demo 和附表](https://www.kaggle.com/datasets/mkechinov/direct-messaging)）。Demo 的批量促销邮件只覆盖 24 天、18 场活动，无法支撑时序设计。正式实验改用全量归档，按客户 ID 的确定性哈希保留约 0.15% 的客户及其邮件轨迹；不使用点击结果筛选客户。

分析样本包括 **595,246** 条客户–活动首次发送记录，涵盖 **14,269** 位客户和 **401** 场活动。活动以类型和 ID 的组合识别。用样本事件表中活动首次观测发送时点构造日历特征，并且只使用该时点之前已发生的历史事件。保留前 30 天构建历史；之后按活动时间划分开发集和最新约 20% 的留出集，训练标签留足 7 天观察时间。留出集在早期实现中已查看，最新数字是修正协议后的同批复跑，不是新的盲测。

## 复现正式结果

以下命令在仓库根目录执行。原始数据和模型权重不入库；如果已经有正式实验的两份 Parquet，可以跳过数据准备。如果只想看结果，不需要下载数据。

### 1. 创建环境

```bash
conda env create -f environment.yml
conda activate 5001
```

环境使用 Python 3.11。V2 需要 PyTorch：Apple Silicon 在 MPS 可用时使用它，否则使用 CPU。设备和库版本可能影响神经网络数值。

### 2. 准备数据

```bash
# 下载 demo 和附表；可选重做 demo 审计
python -m src.download_data
python -m src.audit_data

# 下载约 21.5 GB 的全量压缩归档；已有该文件可跳过
./scripts/parallel_download.sh \
  "https://data.rees46.com/datasets/direct-messaging/messages.csv.gz" \
  data/raw/messages.csv.gz 48 64

# 生成固定客户样本，再建模用的两份 Parquet
python -m src.sample_full_archive --keep-rate 0.0015
python -m src.prepare_data --messages data/raw/full_email_sample.csv
```

数据准备得到 `data/interim/analysis_sample.parquet`（分析行和标签）和 `data/interim/email_events.parquet`（抽样客户的邮件事件，包括用于构建历史的非批量邮件）。**不要用 demo 代替正式样本。**

### 3. 跑模型、生成报告产物与图形

```bash
python -m src.run_experiments
python -m src.report_v1
python -m src.train_v2
python -m src.plot_report
python -m unittest discover -s tests
```

`src.report_v1` 读取完整的等权 V1 结果；`src.train_v2` 从事件表重建最近 32 个事件的序列，不使用旧序列缓存。两者会写入 `reports/`，V2 另将 checkpoint 写入 `data/interim/`。只重画提交报告中的两张新增图时，直接运行 `python -m src.plot_report` 即可，无须训练或读取原始数据。

## 去哪里看结果

| 路径 | 内容 |
|---|---|
| [V1 实验明细](reports/experiment_report.md) | 调参、开发折、留出集和容量指标 |
| [V1 稳健性与解释](reports/v1_robustness.md) | 配对时间块区间、随机期望和逻辑回归系数 |
| [V2 实验明细](reports/v2_report.md) | Rule、Pool、GRU 的整体和容量结果 |
| [图表目录](reports/figures/) | 主报告图、V2 差值图和早期探索性图表 |
| [历史报告](reports/final_report.md) | 修正协议前的历史记录；不作为正式结果来源 |

## 团队

| 成员 | Proposal 中的主要分工 |
|---|---|
| ZHANG Tiankuo | 数据与时点 |
| ZU Zeyuan | 基线与逻辑回归 |
| MENG Quanlin | 历史特征与随机森林 |
| LIU Fengqiong | 评估、解释与稳健性 |
| ZHOU Liangpu | 复现、集成与展示 |
