# ItemScale

**生成式推荐里，怎样用更少的存储唯一表示商品，并在目录持续增长时更新模型？** 这个仓库用 MIND-small 新闻和 Amazon Beauty 评论，比较 Atomic ID、4+4 和 4+1 的下一件商品预测效果。主实验使用四层因果 T5、并行解码、商品级交叉熵，以及按时间划分的验证集。

[学生复现指南](docs/setup/README.md) · [方法图解](docs/method/README.md) · [五种子完整报告](PERIOD.md) · [结果表说明](results/period/README.md) · [实验索引](docs/experiments/README.md) · [排错](docs/troubleshooting/README.md)

## 第一次打开仓库

**先核对已有结果。** 只需要 Git 和 Python 3.11+。私有仓库需要先获得读取权限。

```bash
git clone https://github.com/Jyonn/ItemScale.git
cd ItemScale
python3 reproduce.py verify
```

预期首行是 `Verified frozen codes, 150 stages, 4815 epochs and 360 NDCG@10 summaries.` 这一步从逐种子表重算均值和标准差、核对编码和早停记录。它不下载数据，也不训练。下载仓库后，用浏览器打开 [curves.html](results/period/curves.html) 查看训练曲线。

**再跑一遍 Beauty。** 下面使用 Linux、Python 3.12 和支持原生 BF16 的 NVIDIA GPU。到 smoke 为止都能在 CPU 上完成。具体平台、数据目录、预计资源和可选 Llama 3 路线见[安装与复现](docs/setup/README.md)。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py fetch
python reproduce.py prepare
python reproduce.py smoke
CUDA_VISIBLE_DEVICES=0 python -u reproduce.py train
python reproduce.py report
```

默认只跑 Beauty、种子 2026，包含三个模型共 15 个阶段。训练用仓库自带的[四位语义码](artifacts/README.md)，不需要 Llama 权重或 HDU 账号。结果写入 `outputs/beauty-2026-frozen/`，其中 `comparison.csv` 逐项对照相同种子。学生第一次提交结果时，建议附上这张表、环境版本和 Git 提交号。

**最后复现主表。** 确认单种子流程正常后执行以下命令。相同设置下已完成的训练阶段会复用。

```bash
python reproduce.py fetch --dataset all
python reproduce.py prepare --dataset all
CUDA_VISIBLE_DEVICES=0 python -u reproduce.py train --dataset all --seed all
python reproduce.py report --dataset all --seed all
```

## 怎么读实验

| 实验阶段 | 训练数据 | 验证与测试 |
|---|---|---|
| P1 | History 初训 | P1 前约 20% 选轮次，后约 80% 测试 |
| P2 | 微调完整 P1，对照从头训练 History + P1 | P2 同样按时间切分 |
| P3 | 继续微调完整 P2，对照从头训练 History + P1 + P2 | P3 同样按时间切分 |

下表是 **逐期微调路线** 的测试 NDCG@10，按 2026–2030 五个种子取平均。P1 为初训结果。单种子对照见[结果说明](results/period/README.md)。各期商品和点击分布会变，应在同一行比较模型。

| 数据集 | 测试期 | Atomic ID | 4+4 | 4+1 |
|---|---|---:|---:|---:|
| MIND | P1 | 0.013235 | 0.014540 | 0.014778 |
| MIND | P2 | 0.003660 | 0.004102 | 0.004207 |
| MIND | P3 | 0.003753 | 0.005006 | 0.004473 |
| Beauty | P1 | 0.006505 | 0.009010 | 0.009032 |
| Beauty | P2 | 0.010434 | 0.011972 | 0.011508 |
| Beauty | P3 | 0.013105 | 0.013195 | 0.011003 |

**关键结论**　MIND 上，4+4 微调在两期共 10 次配对中都超过累计重训。Beauty P3 上，4+4 微调在 5 个种子中都落后于重训，均值低 23.04%。4+1 的编码和共享表比 4+4 小 37.5%，但在 Beauty P3 的训练波动更大。[完整报告](PERIOD.md)同时给出重训、跳过更新、标准差、新品覆盖和计算成本。

## 代码从哪里读起

| 路径 | 作用 |
|---|---|
| [reproduce.py](reproduce.py) | 学生入口，统一选择数据集、种子和编码来源 |
| [prepare.py](prepare.py) · [period_split.py](period_split.py) | 构建商品目录、行为序列、验证和测试时间边界 |
| [llama_embed.py](llama_embed.py) · [train_codes.py](train_codes.py) | 可选的文本特征提取和量化器训练 |
| [encode.py](encode.py) · [run.py](run.py) | 可逆地址、编码校验、训练样本打包、候选排名 |
| [model.py](model.py) · [multitask.py](multitask.py) | 因果 T5、4+1 后缀、并行打分和 Item CE |
| [period_train.py](period_train.py) · [period_report.py](period_report.py) | 逐期训练、早停、恢复最佳权重和结果审计 |
| [results/period/](results/period/README.md) | 已发布的基准表和交互曲线 |
| [历史实验](docs/experiments/README.md) | 量化、对齐、多头、Beam Search 等探索 |

仓库保留历史研究脚本。根目录的 `experiment.sh` 运行早期 MiniLM 基线，主表统一从 `reproduce.py` 进入。原始数据、模型权重、逐事件排名和本机凭据不随 Git 分发。
