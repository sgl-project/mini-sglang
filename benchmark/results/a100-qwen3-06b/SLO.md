# 混合负载的交互 SLO

Qwen3-0.6B BF16，单卡 A100-SXM4-40GB，服务端沿用原基线的 FlashInfer、CUDA Graph 上限 64、最大序列长度 4,096 和普通 prefill budget 8,192。在同一张 GPU 上做每组对照。上游提交为 `9a91cfa`，实验使用本目录 [基线报告](README.md) 中的虚拟环境与本地权重快照。

## 结果

两组均采用独立分词进程，开启默认 overlap scheduling。唯一的调度配置差异是启用 `--max-prefill-length-during-decode 2048`。

| 指标 | 上游基线 | 交互优先调度 | 变化 |
| --- | ---: | ---: | ---: |
| 交互延迟 SLO 达标 | 0/60 | **48/60** | **+80 个百分点** |
| 交互 TTFT P95 | 319.23 ms | **45.60 ms** | −85.7% |
| 交互请求内最长 token 间隔 P95 | 833.71 ms | **32.19 ms** | −96.1% |
| 交互 SLO goodput | 0 req/s | **5.79 req/s** | +5.79 req/s |
| 混合负载输出吞吐 | 2,102.46 token/s | 1,962.18 token/s | −6.7% |
| 后台 TTFT P95 | 433.78 ms | 797.30 ms | +83.8% |

优化组五轮中有四轮的 12 个交互请求全部达标。第 4 轮最长 token 间隔 P95 为 160.30 ms，该轮的 12 个交互请求均超标。关闭 overlap、要求生成事件完整返回时，同一 2048-token 设置将达标数从 **0/60 提升到 52/60**，交互最长 token 间隔 P95 从 858.57 ms 降到 33.27 ms，总吞吐下降 9.3%。每轮原始结果见 [slo-rounds.csv](slo-rounds.csv)。

## 优化

`--max-prefill-length-during-decode N` 在已有生成请求时，对 prefill 使用较小的 token budget，每批 prefill 后安排一步 decode。两类 prefill 机会交替进行，一类允许能在本轮完成的短 prompt 提前进入，另一类仍按原来的 FIFO 顺序处理。短 prompt 准入会保留已启动的分段 prefill 所需的剩余 KV 空间。decode 队列空时恢复完整 prefill budget。参数为显式开启项。

## 负载与口径

- 每轮 12 个交互请求，输入 128 token、生成 256 token，在 0 和 280 ms 两波提交。另有 32 个后台请求，输入 3,072 token、生成 32 token，分四波在 80、200、360 和 520 ms 到达。各组使用相同的确定性提示词，采样为 greedy，忽略 EOS。
- 交互请求同时满足 **TTFT ≤ 250 ms** 和 **任意相邻两个 token 事件的时间间隔 ≤ 60 ms** 即达标。请求内先计算最长 token 间隔，跨本轮交互请求计算 P95，再取五轮 P95 的中位数。
- 各组预热一轮，正式记录五轮，达标分母为 60 个交互请求。Goodput 为每轮达标交互请求数除以完整混合负载用时，再取五轮中位数。总吞吐包含后台与交互请求的实际输出 token 事件数。
- 主比较的两端都启用 `--num-tokenizer 1`。共享分词和反分词进程时，1024-token 原型把交互 TTFT P95 从约 339 ms 降到 42 ms，但最长 token 间隔 P95 仍约 100 ms，联合达标为 0/60。独立分词减轻了这里的流式阻塞，它是上游已有的配置项。

## 复现

使用 [基线报告中的环境变量](README.md#复现)，把以下服务端命令中的模型路径指向相同的快照。基线从提交 `9a91cfa` 启动，优化版应用当前代码并添加 SLO 参数。分别启动服务后运行客户端。

```bash
.venv/bin/python -m minisgl --model "$model" --port 29989 \
  --max-seq-len-override 4096 --graph 64 --num-tokenizer 1
```

优化组在上述服务端命令末尾添加 `--max-prefill-length-during-decode 2048`。

```bash
.venv/bin/python benchmark/results/a100-qwen3-06b/mixed_slo.py \
  --model "$model" --allow-short-streams
```

当前提交的 overlap 路径有提前一个 token 结束流的已知行为。客户端会记录发生次数，并按实际收到的事件计吞吐。可在服务端命令前设置 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`，并在客户端命令里省略 `--allow-short-streams`，以要求全部生成事件完整返回。

## 简历表述

> 实现 Mini-SGLang 面向交互 SLO 的调度策略，限制生成期间的 prefill 批量、交错执行 decode，并为短 prompt 提供有界优先机会。在单卡 A100 长短请求混合压测中，交互 SLO 达标率由 0% 提升至 80%，P95 首 token 延迟由 319 ms 降至 46 ms，整体输出吞吐下降 6.7%。
