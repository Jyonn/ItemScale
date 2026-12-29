[首页](../../README.md) / 排错 · [复现命令](../setup/README.md) · [对照表](../../results/period/README.md)

# 按出现问题的阶段排查

| 现象 | 检查和处理 |
|---|---|
| Git 提示 Repository not found | 确认登录的 GitHub 账号已经获得私有仓库权限。能在浏览器里看到仓库后，用同一账号的 Git 凭据克隆。不要把令牌写进 URL。 |
| 只有笔记本或 Mac | 先跑 `python3 reproduce.py verify`。安装依赖后可继续到 `smoke`。正式训练使用 CUDA 和原生 BF16。 |
| 找不到 fcntl | 训练使用 POSIX 文件锁。Windows 请在 WSL2 中创建新的 Linux 虚拟环境。 |
| 安装指定包失败 | 确认 `python -V` 和 `python -m pip -V` 指向同一个 3.12 环境。原机快照的包不可用时先安装 `requirements.txt`，记录不同版本。 |
| 下载失败或摘要不符 | 对照[文件清单](../../SHA256SUMS)与[原始路径](../setup/README.md)。确认不是 HTML 登录页面、不同的 Beauty 版本或重新压缩的文件。先备份异常文件，换成匹配版本再执行 fetch。 |
| 已有数据，但仍提示文件不存在 | 检查 `echo "$ITEMSCALE_DATA"`。环境变量应指向 Amazon 和 MIND 的共同父目录。未设置时使用主目录下的 Data。 |
| 找不到 split.json 或 catalog.jsonl | 先执行 `python reproduce.py prepare --dataset all`，也可只准备本次训练的数据集。原始文件解压与否严格按指南。 |
| catalog 或 codes 校验失败 | 不要重排商品或修改文本。检查 `git status`，确保四位码、配置和预处理脚本来自同一次提交。在新副本重建缓存。 |
| 找不到 loss-codes.pt | 检查是否选了 `--codes local`。复现推荐实验默认使用仓库编码，无需运行历史脚本。 |
| 显存不足 | 用 `nvidia-smi` 确认显卡和空闲显存。先用 Beauty，关闭自己暂时不用的训练任务，或换空闲卡。减小 batch 会改变更新步数，此类结果应单列。 |
| 训练很快就显示 COMPLETE | 查看 `runs/reproduction/` 中已有的 result.json。训练按阶段跳过已完成的任务，也可能由另一个进程持有文件锁。等所有 worker 结束再汇总。 |
| 报告提示 Training incomplete | 确认数据集、种子和编码来源与训练命令一致。用原命令续跑，未完成阶段会重启。 |
| P3 微调和跳过更新的结果一样 | 看 `training.csv` 里该行的 best_epoch。若为 0，说明验证指标选择了原模型。 |
| 结果与首页有差距 | 首页是五种子均值。先核对 `comparison.csv` 里的同种子差值，再检查切分、候选可见性、码本来源和最佳轮次。不要根据测试分数挑种子。 |

## 反馈问题时记录这些信息

```bash
git rev-parse HEAD
python -V
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python reproduce.py verify
```

附上运行命令、最后的报错、数据集、种子和 GPU 型号即可。不要上传原始用户交互、个人凭据或 Llama 权重。
