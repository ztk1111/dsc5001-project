# DSC 5001 数据审计报告
- 数据文件: `/Users/zhangtiankuo/.zcode/workspace/default/dsc5001-project/data/raw/messages-demo.csv`
- 生成时间: 2026-11-16 00:06
- 表头（32 列）: ['id', 'message_id', 'campaign_id', 'message_type', 'client_id', 'channel', 'category', 'platform', 'email_provider', 'stream', 'date', 'sent_at', 'is_opened', 'opened_first_time_at', 'opened_last_time_at', 'is_clicked', 'clicked_first_time_at', 'clicked_last_time_at', 'is_unsubscribed', 'unsubscribed_at', 'is_hard_bounced', 'hard_bounced_at', 'is_soft_bounced', 'soft_bounced_at', 'is_complained', 'complained_at', 'is_blocked', 'blocked_at', 'is_purchased', 'purchased_at', 'created_at', 'updated_at']

## 1. 时间覆盖 (Time Coverage)

- 消息总数: 10,000,000
- 发送时间范围: 2021-04-30 00:02:04 ~ 2021-06-14 23:59:42（跨度 45 天）
- sent_at 缺失: 0.00%

### 按渠道 × campaign 类型

| channel     | campaign_type   |       n |     share |
|:------------|:----------------|--------:|----------:|
| email       | bulk            | 2834010 | 0.283401  |
| email       | transactional   |  798931 | 0.0798931 |
| email       | trigger         | 2138268 | 0.213827  |
| mobile_push | bulk            | 4228385 | 0.422839  |
| mobile_push | transactional   |     140 | 1.4e-05   |
| web_push    | trigger         |     266 | 2.66e-05  |

### 月度消息量（sent_at）

```
sent_at
2021-04    1160265
2021-05    7233343
2021-06    1606392
Freq: M
```

- **bulk email 子集（分析对象）**: 2,834,010 条（占全部 28.34%）
- bulk email 时间范围: 2021-05-18 07:38:53 ~ 2021-06-11 08:10:34（24 天）
- bulk email campaign 数（type+id 唯一键）: 18


## 2. 重复客户覆盖 (Repeated-Customer Coverage)

- bulk email 覆盖客户数: 1,463,419
- 人均 bulk email 数: 均值 1.94，中位数 1，最大 13
- 收到 ≥2 封 bulk email 的客户占比: 34.21%
- 收到 ≥3 封 bulk email 的客户占比: 25.98%
- 收到 ≥5 封 bulk email 的客户占比: 11.43%
- 存在更早邮件（可构建历史特征）的分析行占比: 48.36%
- **结论**: demo 内历史可用性行占比 = 48.36%，历史特征可行性: 碎片化（考虑改用全量归档）


## 3. 标签完整度 (Label Completeness)

- bulk email opened_first_time_at 非缺失率: 17.26%
- bulk email clicked_first_time_at 非缺失率: 2.86%
- 点击时间早于发送时间（异常行）: 0（0.0000%）
- 7 天内点击率（正类占比，未过滤标签窗口成熟度）: 2.70%
- 标签窗口不成熟（距数据末尾 <7 天）: 427,387（15.08%）→ 这些行将被排除


## 4. campaigns 表审计

- 行数 1,907，列: ['id', 'campaign_type', 'channel', 'topic', 'started_at', 'finished_at', 'total_count', 'ab_test', 'warmup_mode', 'hour_limit', 'subject_length', 'subject_with_personalization', 'subject_with_deadline', 'subject_with_emoji', 'subject_with_bonuses', 'subject_with_discount', 'subject_with_saleout', 'is_test', 'position']
- 唯一 campaign 键数: 1,907（type+id）
- bulk email campaign 在 campaigns 表中的匹配率: 100.00%（18/18）
