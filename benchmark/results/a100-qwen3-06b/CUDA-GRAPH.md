# Greedy decode CUDA Graph

Qwen3-0.6B BF16，基于 Mini-SGLang `9a91cfa`，A100-SXM4-40GB。本实验比较两组都已启用 CUDA Graph 时，增设 greedy 专用图的效果。启动时为每个批大小捕获 logits 和 greedy 两条路径。greedy 图在模型原生精度上选出 token ID，跳过整块 FP32 logits 的写回。含随机采样的批次继续走 logits 图。

TP 场景在各 rank 的有效词表分片上先取局部最大值，再一次性收集每行的 `(FP32 score, int32 token ID)` 并在 rank 维度选出最终 token。词表填充被排除，分数并列时保持全词表 argmax 的最小索引语义。Qwen3-0.6B 词表大小为 151,936，TP=2、CUDA Graph 批大小 128 时，词表头每 rank 的 all-gather 输入由 19,447,808 字节（18.55 MiB）变为 1,024 字节（1 KiB）。该计算只覆盖词表头一次 collective 的输入张量大小。

## 双卡在线结果

两张 NVLink 互联的 A100，TP=2，PyTorch NCCL，graph 上限 128，并在两端关闭 overlap scheduling 以要求流式响应完整返回。请求使用 256 个随机输入 token 和 128 个 greedy 输出 token。同批请求并发到达。每档五轮，吞吐取轮次中位数，P95 TPOT 取各轮 P95 的中位数。

| 并发 | logits 图输出 token/s | greedy 图输出 token/s | logits 图 P95 TPOT | greedy 图 P95 TPOT |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 312.00 | 307.49 | 3.06 ms | 3.13 ms |
| 64 | 5,246.04 | 5,966.65 | 11.20 ms | 9.55 ms |
| 128 | 6,523.24 | **7,736.60** | 18.02 ms | **15.01 ms** |

128 并发下，吞吐提升 **18.6%**，P95 TPOT 降低 **16.7%**。单请求吞吐变化为 −1.4%。双图模式增加启动捕获工作，此次双卡服务捕获完成后，rank 0 自由显存由约 3.26 GiB 变为 3.08 GiB。

128 并发的五对流式输出文本摘要全部一致。1 并发也是五对一致，64 并发为四对一致。在线组的请求实际入批时序由服务端决定。离线确定性对照直接比较生成 token ID。另用测试验证词表 padding、跨 rank 并列和 NaN 时的 argmax 行为。

## 单卡离线对照

每轮固定请求数、随机输入 128–512 token、每请求生成 128 token。两轮独立基线各运行五次，优化组运行五次。256 请求时中位数由 15,862 增至 16,127 token/s（+1.7%）。64、128、256 请求三档五对生成 token ID 摘要均一致，共 286,720 个 token ID。另对比使用 padding 的 greedy、随机采样、同批混合采样以及切回 greedy 时的输出。两条路径在固定随机种子下的摘要一致。

逐轮结果见 [cuda-graph-rounds.csv](cuda-graph-rounds.csv)。

## 复现

使用 [基线报告](README.md) 中的环境变量和模型快照。在两张相连的 A100 上分别启动基线与优化版，优化版在服务端命令末尾添加 `--cuda-graph-greedy-sampling`。

```bash
CUDA_VISIBLE_DEVICES=0,1 MINISGL_DISABLE_OVERLAP_SCHEDULING=1 \
  .venv/bin/python -m minisgl --model "$model" --port 29969 \
  --max-seq-len-override 4096 --graph 128 --tp-size 2 --disable-pynccl
```

```bash
.venv/bin/python benchmark/results/a100-qwen3-06b/online.py \
  --url http://127.0.0.1:29969 --model "$model" --concurrency 1 64 128 \
  --repeats 5 --input-length 256 --output-length 128
```

在单卡上，用 `offline_decode.py --model "$model" --requests 256` 运行 logits 图对照。优化版同样添加 `--cuda-graph-greedy-sampling`。
