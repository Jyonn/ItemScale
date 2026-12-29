# ItemScale

[MIND 与 Beauty 五种子 · 4+1、4+4 和 Atomic ID 的按期微调及累计重训](PERIOD.md) · [交互曲线](results/period/curves.html)

[动态更新 · 逐期微调、跳过更新与累计重训](DYNAMIC.md)

[MIND 并行 4+2 的 Warmup 与 Cosine 五种子实验](SCHEDULE.md)

[两位 1024 的 AID、条件双头与 MIND 五种子复验](CONDITIONAL.md)

[4+1 双头融合与五位串行 Beam Search](BEAM.md)

[RQ 四位语义码加一位防碰撞码 · 仅 REC](SUFFIX.md)

[三轮入库对齐与 Atomic ID 对照](ADDRESS_EPOCHS.md) · [单轮实验](ADDRESS.md)

[新品入库对齐与 MIND 五种子排名分析](ARRIVAL.md)

[四层模型、商品级损失与地址对齐实验](MULTITASK.md)

[4+4 推荐实验 · 最低 loss 和最低 coll](CHECKPOINTS.md)

[4+4 与 Atomic ID 的滚动推荐对比（Llama 3 + RQ-VAE）](RECOMMENDATION.md)

[Llama 3 的 PQ-VAE 与 RQ-VAE 码本实验](QUANTIZERS.md) · [基础实验报告](BASELINE.md) · [四期数据统计与分析](WINDOWS.md) · [MIND 全部指标](results/2026/mind-metrics.csv) · [Beauty 全部指标](results/2026/beauty-metrics.csv)

以 TIGER 的语义 ID 和 T5 为基础，研究目录持续增长时，如何低成本地表示商品、唯一寻址，并从新交互中更新推荐模型。

## 一次预测

每个商品的八位编码按 `[s1,s2,s3,s4,a1,a2,a3,a4]` 顺序进入因果 T5 解码器，每位都是独立的序列位置。最近 20 件商品最多占 160 个 token。八个位置各有 256 个码字，输入和输出共用一张 2,048 行的参数表。

```text
商品 i                          下一件商品 i+1
s1 s2 s3 s4 a1 a2 a3 a4
                     │
             第 8 位的隐藏状态
                     └─────────► 8 × 256 个 logits
                                  ├─ 训练时分别监督 8 位
                                  └─ 推理时每个候选查 8 个分数并求和
```

[模型](model.py)使用 T5 的因果自注意力和相对位置偏置，移除交叉注意力。与原始 TIGER 的编码器和逐位解码流程有区别。训练时按物品自回归，在物品内部并行预测。将 8 组交叉熵取平均，无需商品级分类器。对商品 j 的分数为八个位置上对应码字的 logits 之和。各位置的 log-softmax 归一化项对所有候选相同，因此两种写法排名一致。推理只做一次模型前向，按 8,192 件分块计算精确排名，避免同时保留所有候选的中间张量。分数并列时按内部编号升序。

Atomic ID 对照也使用相同宽度、层数和输入输出权重共享，每件商品一个 token。仅此对照使用商品级词表。训练只对截至训练窗口末已出现的商品归一化。预留的未来编号在入库前不参与预测，新行沿用随机初始化。

## 基础实验的目录如何增长

[编码器](encode.py)用冻结的 MiniLM 提取 384 维文本向量。只用 History 目录拟合四个码本，调用 PyPI autoencoders 的 K-means 初始化和量化接口。PQ 把向量分成四组，RQ 依次量化残差。两者均直接量化文本向量，不额外训练神经自编码器。码本、内部编号和已有编码在各期保持固定。

每个外部商品 ID 首次可见时分配一个连续、永久且不复用的内部编号。经 32 位可逆整数置换后拆成四个字节。每一步都是一一映射，四位地址最多覆盖 2³² 件商品。上线需持久化外部 ID 映射并保证分配的原子性。回放中按首次出现顺序保存 catalog.jsonl，追加新行时调用 `append(q, vectors, start)`，其中 start 是下一个空闲编号。

[存储核算](results/storage.json)按 BF16 共享表和 uint8 目录计算。2 亿件、256 维时，Atomic ID 单表 102.4 GB，混合码目录 1.6 GB，共享表约 1.05 MB。此处只统计推荐用的商品表示。模型主干、外部主键映射、离线文本模型、量化器及临时工作区都需另算。全目录打分时间仍随商品数线性增加。[地址检查](storage.py)分批验证 2.01 亿个编号。

## 滚动评测

后续推荐报告在主表列出相同层数、相同数据切分和评测协议的 Atomic ID 结果，分别展示新品、旧商品和整体表现。比较入库更新的增益时，另列相同 History 起点的无更新对照。

| 测试集 | 微调路线 | 从头训练路线 | 冻结路线 |
|---|---|---|---|
| P1 | History 训练 M | 共享同一个 M | M |
| P2 | M 在 P1 上微调得到 M′ | History + P1 从头训练 | M |
| P3 | M′ 在 P2 上微调得到 M″ | History + P1 + P2 从头训练 | M |

- [MIND-small](https://huggingface.co/datasets/huyva/MIND-small) 仅使用 train 的 50,000 名用户。每人取一次已有点击历史，11 月 9–10 日、11–12 日、13–14 日分别作为 P1、P2、P3。文章以首次进入历史或曝光的时间入库，曝光负例只用于判定可见性。dev 的用户构成变化较大，留作后续分析。
- [Amazon Beauty 5-core](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/) 按全局交互时间的 70%、80%、90% 分位日期划分，边界当天统一放进下一期。评论视为一次交互，首次评论日期代理商品入库时间。5-core 本身有全期筛选偏差。
- 每个正例使用严格早于当前时间的最多 20 件历史。相同时刻的多个正例共享前缀，整组完成后按原文件次序加入历史。无任何历史的目标单列计数并跳过。期内模型权重冻结，用户历史随事件更新。评测范围为当时可见的全目录，保留重复商品。新商品指本期才进入目录的商品。
- 训练 History 和从头训练均为 3 轮，学习率 0.001。微调仅用上一期新目标，保留跨期历史上下文，每次重置 AdamW，1 轮，学习率 0.0003。128 维、2 层、4 头、batch 256、种子 2026。MIND 的 History 连续前缀打包监督，长序列分块时保留 10 件重叠历史。所有评分按正例平均，配对区间按用户聚类，未涵盖跨种子的训练波动。

## 在 HDU 复现

原始数据与 MiniLM 权重保存在 `~/Data`。预处理文件、模型权重和逐目标排名保存在仓库内的 cache 和 runs，均由 Git 忽略。仅提交源码及汇总结果。选择空闲 GPU 后执行以下命令。

```bash
cd ~/Code/ItemScale
.venv/bin/python -m pip install -r requirements.txt
bash experiment.sh
.venv/bin/python storage.py
```

复用缓存跑单个数据集时，可用 `.venv/bin/python run.py mind --models pq rq atomic`，再执行 `.venv/bin/python report.py mind`。复用同名输出路径会覆盖该次结果。更换文本模型、目录或切分时请另建运行目录并重新生成缓存。
