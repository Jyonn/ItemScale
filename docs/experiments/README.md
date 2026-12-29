[首页](../../README.md) / 实验索引 · [当前主实验复现](../setup/README.md)

# 按研究问题查找实验

第一次复现请先看[当前主实验](../../PERIOD.md)。历史报告各自保留当时的训练和评测协议，便于追溯研究过程。固定轮数、全期测试和验证后测试的数字不可直接混合。

| 想回答的问题 | 报告 | 主要代码 |
|---|---|---|
| 哪种商品表示更适合增量更新？ | [五种子按期早停](../../PERIOD.md) | [学生入口](../../reproduce.py) · [训练](../../period_train.py) · [汇总](../../period_report.py) |
| 数据随时间怎样变化？ | [四期统计](../../WINDOWS.md) | [窗口统计](../../window_stats.py) · [验证与测试漂移](../../period_shift.py) |
| 只训练几轮会有什么不同？ | [早期动态更新](../../DYNAMIC.md) | [训练](../../dynamic.py) · [对照](../../dynamic_report.py) |
| 地址如何解决碰撞？ | [4+1 防碰撞](../../SUFFIX.md) · [地址与语义贡献](../../SCORE_PARTS.md) | [后缀分配](../../multitask.py) · [分项打分](../../score_parts.py) |
| 并行与串行解码怎样比较？ | [Beam Search](../../BEAM.md) · [条件双头与 4+2](../../CONDITIONAL.md) · [学习率调度](../../SCHEDULE.md) | [自回归](../../ar_beam.py) · [多头](../../conditional.py) |
| 训练对齐任务有用吗？ | [多任务学习](../../MULTITASK.md) · [入库对齐](../../ARRIVAL.md) · [只更新地址](../../ADDRESS.md) · [多轮对齐](../../ADDRESS_EPOCHS.md) | [多任务](../../multitask.py) · [入库](../../arrival.py) · [地址参数](../../address_only.py) |
| Atomic ID 为什么能命中新品？ | [随机行置换实验](../../ATOMIC_COLD.md) | [对照核验](../../audit_atomic.py) |
| 如何选择量化器和检查点？ | [PQ/RQ-VAE](../../QUANTIZERS.md) · [最低 loss 与最低碰撞](../../CHECKPOINTS.md) · [早期推荐对照](../../RECOMMENDATION.md) | [训练码本](../../train_codes.py) · [审计](../../codebook_report.py) |
| 项目最初的基线是什么？ | [MiniLM 实验](../../BASELINE.md) · [原始说明](../../LEGACY.md) | [历史脚本](../../experiment.sh) |

## 复现范围

学生入口覆盖当前两套数据、三种模型、五个种子、初训与两轮增量更新和重训。无需依次运行历史实验。早期报告的某些审计脚本会读取当时保存的逐事件排名或特定检查点，这些大文件没有纳入 Git。仓库保留其源码和汇总结果。历史脚本可能覆盖同名输出，建议在另一个副本研究。
