[首页](../README.md) / 发布编码 · [如何重训](../docs/setup/README.md)

# 四位语义码

这两个二进制文件来自冻结的 Llama 3 + RQ-VAE EMA Reset 最低 loss 检查点。每行对应按入库顺序排列的一个内部商品编号。只包含四个无符号字节，没有文件头、外部 ID、原文、用户行为或模型权重。

| 文件 | 形状 | 字节数 | 最优轮次 |
|---|---|---:|---:|
| [mind.rq4](mind.rq4) | 51,282 × 4 | 205,128 | 150 |
| [beauty.rq4](beauty.rq4) | 12,101 × 4 | 48,404 | 3056 |

```python
import numpy as np
codes = np.fromfile("artifacts/beauty.rq4", dtype=np.uint8).reshape(-1, 4)
print(codes.shape, codes[0])
```

只有严格按 [prepare.py](../prepare.py) 生成的同一目录才能将每一行映射回商品。不要按商品 ID 重新排序。[加载函数](../run.py)比较目录 SHA-256，重新计算四位地址后再对照[原始八位矩阵摘要](../results/llama3-loss/config.json)。4+1 在同一前四位上重新分配组内序号。发布文件只为复现当前两套目录服务，新文本需要使用同一量化器编码，或按[量化路线](../docs/setup/README.md)自行训练并重新生成整套编码。
