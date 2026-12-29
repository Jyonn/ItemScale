[首页](../../README.md) / 学生复现指南 · [方法](../method/README.md) · [结果](../../results/period/README.md) · [排错](../troubleshooting/README.md)

# 从空目录到五种子主表

先选一条路线。以下所有命令均在仓库根目录运行，默认数据根目录是 `~/Data`。没有学校服务器账号也可以运行。

| 路线 | 机器 | 需要准备 | 得到什么 |
|---|---|---|---|
| A 核对参考结果 | 任意安装 Python 3.11+ 的电脑 | 仓库 | 表格、编码摘要和早停逻辑核验 |
| B 跑通模型 | Linux 或 macOS CPU，Windows 建议 WSL2 | 原始数据、Python 环境 | 重建目录，三种模型各更新一步 |
| C 复现推荐训练 | Linux + 支持原生 BF16 的 NVIDIA GPU | B 的产物、仓库中的四位码 | 同种子的训练曲线、排名和测试结果 |
| D 复现量化流程 | CUDA GPU，能够加载 8B 模型 | 另需有权使用的 Llama 3 权重 | 自己的语义码及用它训练的推荐模型 |

C 最适合验证主表。D 适合研究表征学习，重新训练产生的码本可能不同。两条路线的推荐检查点分开保存。

## A　拿到代码并核对参考结果

```bash
git clone https://github.com/Jyonn/ItemScale.git
cd ItemScale
git rev-parse HEAD
python3 reproduce.py verify
```

私有仓库需先获得权限。这个检查只使用标准库，重建完整 4+4 编码的 SHA-256，从逐轮记录核对最佳轮次、早停和步数，再从五个种子的测试指标复算均值与样本标准差。它无法独立验证每个请求的排名，后者需要自己完成路线 C。

## B　准备数据，先用 CPU 验证一个小批次

### 1. 创建环境

建议用 CPython 3.12。训练依赖 POSIX 文件锁，Windows 请在 WSL2 的 Linux 文件系统中运行。先确认终端能执行 Git、curl 和 Python。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover
```

参考机器是 Linux x86_64、Python 3.12.3、RTX 6000D，PyTorch 2.9.1 搭配 CUDA 12.8。主依赖见 [requirements.txt](../../requirements.txt)。如需对齐原实验的 NumPy、分词器等关键版本，可在新环境中改用 `python -m pip install -r requirements-hdu.txt`。这是原机关键包快照，未锁定全部传递依赖。CPU 机器若只做检查，可以先装 CPU 版同版本 PyTorch。

### 2. 下载数据

```bash
# 可选。若设置，后续每个新终端都要设置相同路径。
export ITEMSCALE_DATA="$HOME/Data"
python reproduce.py fetch --dataset beauty
python reproduce.py prepare --dataset beauty
python reproduce.py smoke --dataset beauty
```

`fetch` 只下载所选数据集，先写临时文件，通过 [SHA-256](../../SHA256SUMS) 校验才保存。已有文件会核对并复用。按来源的使用条款获取数据。不能自动下载时，可以手动放置以下原始文件，保留原文件名、压缩格式与行尾。

| 数据源 | 相对 `ITEMSCALE_DATA` 的路径 | 注意事项 |
|---|---|---|
| [Amazon Beauty 5-core](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz) | `Amazon/reviews_Beauty_5.json.gz` | 早期 Amazon 5-core，切勿换成 Reviews 2023 |
| [Beauty 商品元数据](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz) | `Amazon/meta_Beauty.json.gz` | 保持 gzip 压缩 |
| [MIND-small train](https://huggingface.co/datasets/huyva/MIND-small/tree/main/train) | `MIND/train/news.tsv`、`MIND/train/behaviors.tsv` | 主实验只读 train，验证集在各期内部切出 |

两套原始输入在参考机上合计约 266 MiB。还需为 Python、CUDA 依赖、预处理缓存和训练输出预留空间。原实验 150 个阶段的推荐检查点及排名合计约 1.4 GiB。可选的 Llama 3 路线另需约 15 GiB 权重及额外缓存。

### 3. 检查预处理结果

`prepare` 写入 `cache/<dataset>/`，独立重放一次事件并逐文件对照，随后核对各期样本数与边界。`smoke` 校验商品顺序和 RQ 码，对 P1 的前四个样本做一次 CPU 参数更新与排名，不落盘模型。它用同一小批样本验证接口，打印的 CE 没有测试意义。

| 数据集 | 用户数 | History / P1 / P2 / P3 期末商品数 | 各期可预测目标数 |
|---|---:|---|---|
| Beauty | 22,363 | 11,477 / 11,775 / 11,959 / 12,101 | 100,793 / 15,954 / 16,664 / 17,525 |
| MIND | 50,000 | 33,195 / 37,797 / 44,631 / 51,282 | 876,950 / 41,635 / 98,947 / 94,456 |

## C　训练推荐模型

### 1. 先跑 Beauty 的 2026 号种子

```bash
export OMP_NUM_THREADS=3
export CUDA_VISIBLE_DEVICES=0
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported(including_emulation=False))'
python -u reproduce.py train --dataset beauty --seed 2026
python reproduce.py report --dataset beauty --seed 2026
```

最后两个布尔值应为 `True`。默认一次跑三种模型，每个模型训练五个阶段。参考机器上这组任务训练与验证时间合计约 1.07 GPU 小时，全部任务约 15.36 GPU 小时，按已发布 [training.csv](../../results/period/training.csv) 的 train_s 和 valid_s 相加，未含预处理和最终测试。显存和用时会随设备而变，原机显存容量不代表最低要求。

查看 `outputs/beauty-2026-frozen/comparison.csv`。应有 21 行数据，按模型、种子、时期、策略逐项对照。第一次复现重点看 [Beauty 单种子表](../../results/period/README.md)，避免用单种子对比五种子均值。

### 2. 扩展到完整矩阵

```bash
python reproduce.py fetch --dataset all
python reproduce.py prepare --dataset all
python reproduce.py smoke --dataset all
CUDA_VISIBLE_DEVICES=0 python -u reproduce.py train --dataset all --seed all
python reproduce.py report --dataset all --seed all
```

- `--dataset` 支持 `beauty`、`mind`、`all`。默认 Beauty。
- `--seed` 支持 2026 到 2030 的整数或 `all`。默认 2026。两个选择可以自由组合。
- 两张卡时，可在两个终端运行相同的训练命令，各自设置不同的 `CUDA_VISIBLE_DEVICES`。同一工作目录内通过文件锁领取独立阶段。所有进程结束后再运行一次 `report`。
- 断开后重跑同一训练命令会跳过已写好 `result.json` 的阶段，中断的阶段从头开始。请勿在训练时重建缓存。修改代码、数据或超参数后用另一个干净副本，避免误用已有检查点。
- 完整复现输出位于 `outputs/all-all-frozen/`。检查应有 150 个训练阶段、210 个整体对照项。实际轮数由验证集决定，可以与参考的 4,815 条逐轮记录不同。

## D　可选，从 Llama 3 开始重训 RQ-VAE

先执行 B 的下载和预处理。使用你有权访问的 [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) 基座模型。将 Hugging Face 格式的模型配置、分词器、权重索引与四个 safetensors 分片放到 `$ITEMSCALE_DATA/Meta-Llama-3-8B/`，未设置环境变量时使用 `~/Data/Meta-Llama-3-8B/`。不要把访问令牌或模型权重放进仓库。

```bash
export CUDA_VISIBLE_DEVICES=0
python -u llama_embed.py beauty
python -u train_codes.py beauty rqvae ema-reset
python reproduce.py smoke --dataset beauty --codes local
python -u reproduce.py train --dataset beauty --seed 2026 --codes local
python reproduce.py report --dataset beauty --seed 2026 --codes local
```

要跑 MIND，将以上命令中的 `beauty` 换成 `mind`。两套语义码都生成后，可在最后两个命令使用 `--dataset all --seed all --codes local`。提取脚本检查权重分片摘要，使用最后一个非填充 token，最大文本长度 96，输出 4096 维向量。量化只训练 History，分别保存 loss 和 coll 最优模型，推荐使用最低 loss 对应的编码。两项指标任一严格改善就重置 patience=100，无 epoch 上限。

| 文件或目录 | 内容 |
|---|---|
| `cache/<dataset>/llama3/embedding.pt` | 冻结文本向量 |
| `runs/llama3/<dataset>/rqvae/ema-reset/` | 配置、逐轮 trace、最佳模型和完整编码 |
| `runs/reproduction/<dataset>/<seed>/` | 使用发布编码的推荐训练 |
| `runs/reproduction/local/<dataset>/<seed>/` | 自训码本的推荐训练 |
| `outputs/<dataset>-<seed>-<codes>/` | 复现后生成的 CSV |

若继续沿用原始编码，省略 `--codes local` 即可。两种来源都会检查目录顺序及来源一致性。自训码本允许最优轮次变化，编码不必与已发布文件逐字节相同。
