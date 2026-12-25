# Mini-SGLang 单卡性能实测

[混合负载 SLO 优化实验](SLO.md)记录了后续的调度改动、配置和完整对照结果。

[Greedy CUDA Graph 优化实验](CUDA-GRAPH.md)记录了专用图的词表通信优化、双卡在线吞吐和单卡输出一致性。

2026-12-25，官方仓库提交 `9a91cfafe754aa85daee49998176275667eb58f2`。单卡 NVIDIA A100-SXM4-40GB，Qwen3-0.6B BF16，模型快照 `c1899de289a04d12100db370d81485cdf75e47ca`，FlashInfer `0.7.8`，PyTorch `2.9.1+cu128`，Transformers `4.57.3`。离线与在线使用各自的一张空闲 A100，每组对照固定在同一张卡。延迟通过本机回环 HTTP 测得。

## 基线与消融

官方离线脚本每种设置运行一次。启用 overlap scheduling 时吞吐为 **8,877.11 token/s**，用时 15.09 s。关闭后为 7,734.40 token/s、17.32 s。同一负载下，启用 overlap 的输出吞吐高 **14.8%**。

| 在线随机输入并发 | 输出 token/s | 请求/s | TTFT P95 | TPOT P95 | E2E P95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 434.45 | 3.42 | 16.59 ms | 2.18 ms | 292.23 ms |
| 16 | 4,067.26 | 32.03 | 77.86 ms | 3.57 ms | 498.59 ms |
| 64 | **8,123.64** | 63.97 | **259.00 ms** | 6.49 ms | 994.36 ms |

重新启动基线服务后，64 并发复测得到 8,110.80 token/s、TTFT P95 259.68 ms。

| 在线共享前缀并发 | naive 输出 token/s | Radix 输出 token/s | naive TTFT P95 | Radix TTFT P95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 408.26 | 418.00 | 27.07 ms | 18.43 ms |
| 16 | 2,428.17 | 3,718.00 | 224.42 ms | 87.78 ms |
| 64 | 3,436.51 | **5,294.32** | 823.99 ms | **424.45 ms** |

在线共享前缀负载的 64 并发组，启用已有的 Radix Cache 使输出吞吐提高 **54.1%**，TTFT P95 下降 **48.5%**。该结果对应预热前缀、固定长度输出和同步提交的合成请求。

在线随机输入的 64 并发组，关闭 CUDA Graph 后吞吐为 6,153.59 token/s、TPOT P95 为 9.07 ms。启用 CUDA Graph 后吞吐高 **32.0%**，TPOT P95 低 **28.4%**。1 并发时输出吞吐由 141.32 增至 434.45 token/s。

## Decode 调度原型

在独立 worktree 中批量构造 decode 的 token 位置和请求表索引，并为单 token 页写入增加批量路径。专项离线测试的 5 对输出 token ID 摘要全部一致。原型补丁见 [decode-metadata.patch](decode-metadata.patch)。

| cProfile 累计耗时，单次 64 请求负载 | 上游 | 原型 |
| --- | ---: | ---: |
| `_make_positions` | 28.72 ms | 2.63 ms |
| `_make_input_tuple` | 17.61 ms | 3.58 ms |
| `_write_page_table` | 43.35 ms | 9.83 ms |
| `_prepare_batch` | 148.38 ms | 74.70 ms |

三个索引函数的累计耗时减少 **82.1%**，整体 batch 准备耗时减少 **49.7%**。全流程离线吞吐中位数从 10,969.41 到 10,991.19 token/s，变化 **+0.2%**。这个原型目前证实的是调度开销下降。在启用 overlap 的负载下，缩减的 CPU 开销大部分可被 GPU 执行覆盖，这一解释还可用 CUDA timeline 进一步验证。

在线随机输入的 64 并发组，原型吞吐为 8,116.47 token/s，落在两次基线结果之间。流式并发测试的整批输出文本摘要在两次基线之间也有差异。逐 token 的一致性结论来自上面的确定性离线对照。原型通过 6 项已有测试和 5 项 CUDA 元数据检查，覆盖 decode padding、prefill 位置索引、单 token 页写入和多 token 页写入。

## 后续改进

1. **先用混合流量验证调度策略。** 当前调度器在有可运行 prefill 时优先处理 prefill。用长短 prompt 分批到达、已在 decode 的请求交错运行，再对照 2K、4K、8K prefill budget，或实验限制连续 prefill 轮数。用 TTFT P95 和 TPOT P95 判断是否改善尾延迟，同时记录吞吐。入口见 [scheduler.py](../../../python/minisgl/scheduler/scheduler.py#L219)。
2. **再看 GPU 关键路径。** 用 GPU timeline 拆开 FlashInfer 的 ragged page-table gathering、attention plan 和实际 decode。源码里每轮按请求切片并拼接 KV 索引，适合作为批量 gather 的候选。FlashInfer plan 复用 pinned staging buffer，尝试重叠前应保留缓冲区生命周期与 stream 依赖。入口见 [fi.py](../../../python/minisgl/attention/fi.py#L190)。

## 简历表述

> 在单卡 A100 上搭建 Mini-SGLang 可复现压测和性能剖析流程，复现 Qwen3-0.6B 官方离线工作负载（8.88K 输出 token/s）。通过消融验证 Radix KV 缓存在 64 并发共享前缀场景下提升输出吞吐 54.1%、降低 P95 首 token 延迟 48.5%。

> 实现 Mini-SGLang decode 元数据批量构造原型，降低 batch 准备阶段累计耗时 49.7%，并验证 5 轮共 40,960 个生成 token ID 逐轮一致。

## 测量口径

- 官方离线脚本用种子 0 生成 256 个请求，每个输入和输出长度均在 100–1,024 token 之间，temperature 0.6。它按设定生成量报告输出吞吐，统计从 `LLM.generate` 开始到整批返回结束的时间。
- 在线随机输入为 512 token，每请求最多生成 128 token，greedy，忽略 EOS。每轮同时提交一批请求，每个并发档测 3 轮。聚合取每轮吞吐、每轮 P95 等指标的中位数。每轮请求使用不同但可复现的输入。服务端用 `--graph 64`、`--max-seq-len-override 4096`、`--page-size 1` 和默认 8,192-token prefill budget。Radix、FlashInfer 和 overlap scheduling 为基线设置。
- 在线共享前缀负载使用约 1,536 token 的共享前缀和各自约 128 token 的后缀。每轮用独立的前缀预热，使用 Radix 和 naive 做同负载对照。缓存预热耗时在请求波次计时之外。
- 在线吞吐按客户端收到的 token 事件计数，包含携带空文本的 token 事件。TTFT 从客户端发送请求前到第一个 token 事件。TPOT 按每请求 `(末 token 到达时间 - 首 token 到达时间) / (收到的 token 数 - 1)` 计算。E2E 计到流结束。连接管理、请求排队、分词和反分词都反映在线测速结果。
- 在本次使用 overlap 的在线主要场景里，`max_tokens=128` 的请求都只收到 127 个 token 事件。对同一条 `max_tokens=16` 的请求，启用 overlap 收到 15 个事件，关闭后收到 16 个。源码在处理上一轮输出之前推进当前轮，结束状态读取自已推进的请求。对照检查见 [online-rounds.csv](online-rounds.csv)，相关代码见 [scheduler.py](../../../python/minisgl/scheduler/scheduler.py#L83)。
- Decode 原型专项离线测试每轮 64 个随机请求，输入 128–512 token，最多生成 128 token，greedy，忽略 EOS。每组 5 轮，在轮次之外预热，再追加独立的 cProfile 轮。吞吐按引擎实际返回的 token ID 计数，逐轮比较 token ID 摘要。

逐轮结果及 profile 摘要见 [offline-rounds.csv](offline-rounds.csv)、[online-rounds.csv](online-rounds.csv) 和 [profile.csv](profile.csv)。

## 复现

在仓库根目录运行。若当前机器的 FlashInfer JIT 缓存使用 CUDA 13.0 构建，需让运行时找到对应的 `libcudart.so.13`。本机系统默认 GCC 9 无法编译项目使用的 C++20 扩展，测速进程使用 GCC 13。

```bash
export CUDA_HOME="$HOME/cuda/cuda-13.0"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 NVCC_CCBIN=/usr/bin/g++-13
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MAX_JOBS=4 RAYON_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
model="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
perf=benchmark/results/a100-qwen3-06b
```

本地快照避免 Transformers 在加载 tokenizer 时访问模型仓库。官方离线脚本在临时副本中仅替换模型路径，其他设置随上游脚本。

```bash
bench_copy=$(mktemp /tmp/minisgl-offline.XXXXXX.py)
sed "s#\"Qwen/Qwen3-0.6B\",#\"$model\",#" benchmark/offline/bench.py > "$bench_copy"
.venv/bin/python "$bench_copy"
MINISGL_DISABLE_OVERLAP_SCHEDULING=1 .venv/bin/python "$bench_copy"
```

在线服务端和客户端分别在两个终端运行。测试共享前缀对照时，重启服务端并在第二组附加 `--cache-type naive`。测试 CUDA Graph 时，将 `--graph 64` 改为 `--graph 0`。服务端 ready 后再启动客户端。

```bash
.venv/bin/python -m minisgl --model "$model" --port 29979 --max-seq-len-override 4096 --graph 64
```

```bash
.venv/bin/python "$perf/online.py" --model "$model"
.venv/bin/python "$perf/online.py" --model "$model" --workload shared
```

Decode 原型从独立 worktree 加载。两组测试顺序运行。

```bash
prototype=$(mktemp -d /tmp/minisgl-decode-XXXXXX)
git worktree add --detach "$prototype" 9a91cfa
git -C "$prototype" apply "$PWD/$perf/decode-metadata.patch"
.venv/bin/python "$perf/offline_decode.py" --model "$model" --profile /tmp/minisgl-before.prof
PYTHONPATH="$prototype/python" .venv/bin/python "$perf/offline_decode.py" --model "$model" --profile /tmp/minisgl-after.prof
```
