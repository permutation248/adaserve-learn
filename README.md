# AdaServe 学习与运行仓库

这个仓库保留 AdaServe 作者的原生 C++/CUDA 实现，并加入已经跑通的 Qwen3 模型适配与事件日志。默认使用 **Qwen3-8B 目标模型 + Qwen3-0.6B 草稿模型、FP16、单 GPU**。自己的实验入口和结果都放在 `temp/`，便于区分上游代码与学习实验。

**源码学习入口：[temp/PIPELINE_GUIDE.md](temp/PIPELINE_GUIDE.md)**。从 SLO 含义、实际运行结果出发，沿启动脚本、C++ 入口和推测解码循环，定位论文算法对应函数与源码行号。

## 与论文和上游的关系

```text
AdaServe-Artifact-Evaluation：论文的环境与实验脚本
  └─ adaserve 子模块 → FlexFlow Serve 的固定版本 7f07ba2
      ├─ 已有的 AdaServe：推测树、按 SLO 选择 token、大模型验证
      └─ 本仓库补丁：Qwen3 模型适配、构建兼容、可观测事件
```

AdaServe 作者是在 FlexFlow Serve 基础上实现算法。原始仓库虽然保留 `FlexFlow`、`SpecInfer` 和 `SpecScheduler` 命名，其固定版本已经包含 AdaServe 的 SLO 分配与树选择逻辑。本仓库将这个引擎直接放在根目录，使 Qwen3 补丁作为普通源码文件进入 Git；没有重新实现论文调度算法。

- 论文复现包装仓库：[zikun-li/AdaServe-Artifact-Evaluation](https://github.com/zikun-li/AdaServe-Artifact-Evaluation)，基准提交 `dbae1c30319f70c73b0f512ba2e5710003382786`。
- 原生引擎：[flexflow/flexflow-serve](https://github.com/flexflow/flexflow-serve/tree/7f07ba2bf98c505c86dd4c1bacb6384454fa37a5)，基准提交 `7f07ba2bf98c505c86dd4c1bacb6384454fa37a5`。
- 原上游说明保存在 `README.upstream.md`；原论文实验包装保存在 `paper-artifact/`。这些是来源与参考材料，默认运行入口见下文。
- `temp/provenance/` 保存来源记录与原 Qwen3 补丁。原上游 CI 另存 `paper-artifact/flexflow-workflows/`，不会在本学习仓库自动运行。
- 原 `ai-infra` 下的仓库入口已移除；原包装仓库留档在 `temp/archive/artifact-checkout/`。当前入口、模型、环境与运行依赖都位于此独立项目内。

## 基本用法

在已配置好的服务器上：

```bash
cd /root/autodl-tmp/adaserve

# 只检查依赖、tokenizer、动态库，并保存计划命令；不运行 GPU 推理
bash temp/run_pipeline.sh --dry-run

# 完整基础流程：短 reference → 64-token 校准 → 三请求 256-token 上限
bash temp/run_pipeline.sh

# 独立 smoke：短 reference → 三请求，使用明确标记的初始延迟表
bash temp/run_smoke.sh
```

每次调用都会创建新的 `temp/runs/<UTC时间>-<模式>-<随机后缀>/`，不会复用旧运行目录。终端会打印路径；原生输出、事件、完整参数和错误都留在该次目录中。`--dry-run` 的状态是 `not_run`，不会显示推理验证通过。

独立 smoke 也可以使用某次完整流程的校准表：

```bash
bash temp/run_smoke.sh --latency-config temp/runs/<某次运行>/calibrated_latency.json
```

脚本从自身位置推导项目根目录，不依赖当前工作目录，不引用以前的 `ai-infra` 路径。默认取得项目父目录的 `.gpu-validation.lock`，在本服务器就是 `/root/autodl-tmp/.gpu-validation.lock`，整个流程只持有一层锁；与其他实验共用此锁可避免争用 GPU。

常用覆盖项：

```bash
CUDA_VISIBLE_DEVICES=0 bash temp/run_pipeline.sh
ADASERVE_GPU_LOCK=/path/to/shared.lock bash temp/run_smoke.sh
ADASERVE_PYTHON=/path/to/python bash temp/run_pipeline.sh --dry-run
ADASERVE_BINARY="$PWD/temp/build/native/inference/spec_infer/spec_infer" \
  bash temp/run_pipeline.sh
```

`ADASERVE_BINARY` 应指向采用 `build/inference/spec_infer/spec_infer` 布局的构建结果；脚本会优先加载该构建目录及其 `deps/legion/lib` 中的库，避免新二进制误用旧 `libflexflow`。默认每个原生进程超时为 1800 秒，可用 `--timeout-seconds` 修改。`--run-label` 可为该次结果加上简短标签。

## 一次 pipeline 做什么

| 阶段 | 输入与目的 | 通过条件 |
|---|---|---|
| 环境检查 | 检查可执行文件、动态库、模型记录，核对源与转换后的 tokenizer | 文件齐全、库能解析、输入 token ID 一致 |
| Reference | 一个“法国首都是哪里”的短输入，最多 8 个生成 token | 与已有 HF greedy token 序列完整匹配，并由 EOS 正常结束 |
| Calibration | 三个固定请求，最多 64 个生成 token | 原生执行链完整，记录实际验证与草稿延迟；允许在长度上限截断 |
| Final | 同三个请求，生成上限 256 | 三个不同 GUID、各完成一次、全部 EOS 结束，以及核心事件和 token 提交检查通过 |

三条请求分别讨论 KV cache、编写 `clamp` 函数、解释 speculative decoding，SLO 比例依次为 `0.5 / 1.0 / 2.0`。原始输入在 `temp/fixtures/three_requests.json`，每次运行会保存实际输入与 token ID。

校准以实际日志中 target verification 延迟的中位数构造小型延迟表，未观测到的 batch size 会明确标为线性外推。这里用验证延迟作为 SLO 参考值，**没有单独测量自回归 baseline**，不能据此比较论文性能。

## 如何看结果

```text
temp/runs/<本次运行>/
├── environment.json           环境、来源记录、入口/实际核心动态库/输入哈希
├── initial_latency.json       初始延迟配置及其适用范围
├── reference/                 短输入的原生验证
├── calibration/               仅完整 pipeline：64-token 校准
├── calibrated_latency.json    仅完整 pipeline：实测/外推的延迟表
├── final/
│   ├── inputs.json            实际 trace
│   ├── tokenized_inputs.json  预期输入 token ID
│   ├── command.json           参数数组与工作目录
│   ├── command.txt            可复制的完整命令
│   ├── native.log             原生 stdout 与 stderr
│   ├── exitcode               原生退出码
│   ├── process_timing.json    运行时间，不含等待 GPU 锁
│   ├── requests.json          原生生成结果
│   ├── emission.json          原生 emission 输出
│   ├── events.json            解析后的原生事件
│   ├── malformed_events.json  无法解析的事件，非空则机器检查失败
│   ├── generated_outputs.md   便于阅读的生成文本
│   └── summary.json           逐项检查、请求证据、SLO 实际达成率
└── summary.json               本次流程总状态
```

机器检查保留原来 14 项验证的目的，并增加严格 EOS、唯一完成事件、输入 token ID、完成 token 数与日志解析检查。发生进程错误或检查失败会停止后续阶段，顶层 `summary.json` 保留失败原因，脚本退出非零。

**SLO 调度逻辑执行成功与 SLO 达标是两个结果。** 脚本要求观察到 SLO 分配、token 选择及验证事件，但不要求三条请求满足 SLO；实际比例写入 `slo.attainment_rate`，包括可能出现的 `0/3`。机器检查不会自动将生成文本判为质量合格，`manual_review.status` 默认始终是 `not_performed`。

Reference 使用 `temp/fixtures/hf-qwen3-8b-reference.json` 中此前在 A800 上记录的 HF eager FP16 结果；本流程重新运行的是原生引擎，没有重新运行 Hugging Face。比较仅去除 HF 结果末尾的一个 EOS，再比较全部 token；原生完成事件也必须记录 EOS。这个短输入相等不代表整个模型在所有输入上的数值等价。

迁移时还在新 `.venv` 中独立重跑过一次 HF 参考，记录在服务器本地的 `temp/migration/fresh-hf-qwen3-8b-reference.json`，与固定 fixture 的 token 一致。型号检查同时核对 8B 的层数、hidden size、attention heads 和转换记录中的模型 ID，避免仅凭同属 Qwen3 架构误认模型。

## 目录与环境

```text
adaserve/
├── src/、include/、inference/  原生引擎及已保留的 Qwen3 补丁
├── deps/                      固定版本的上游 Git 子模块
├── paper-artifact/            原论文实验包装与上游 CI 参考材料
├── README.upstream.md         原 FlexFlow README
├── temp/
│   ├── run_pipeline.sh        完整基础流程
│   ├── run_smoke.sh           独立 smoke
│   ├── scripts/pipeline.py    路径、锁、运行、校准与检查实现
│   ├── fixtures/              固定请求与 HF 期望值
│   ├── provenance/            上游版本与补丁来源
│   ├── archive/               迁移前的运行记录
│   └── runs/                  新运行记录；不提交 Git
├── build/                     本服务器已编译的原生引擎；不提交 Git
├── .venv/                     本服务器 Python 环境；不提交 Git
└── .runtime/                  模型与原生运行依赖；不提交 Git
```

学习代码可按依赖一起克隆：

```bash
git clone --recurse-submodules https://github.com/permutation248/adaserve-learn.git
cd adaserve-learn
```

Git 仓库包含源码、补丁和测试入口，不包含模型权重、虚拟环境和已编译二进制。新机器需要另行下载模型、转换成原生格式并编译，不能只克隆后直接推理。现有服务器采用 NVIDIA A800 80GB、CUDA 12.1、cuDNN 8 和 NCCL 依赖；主机仍须提供 CUDA、驱动与 cuDNN。可用 `CUDNN_LIB_DIR`、`CUDA_HOME` 覆盖库目录。

构建环境与详细说明见 [temp/BUILD.md](temp/BUILD.md)，可复用入口是 [temp/build_native.sh](temp/build_native.sh)。该入口默认只检查配置；`--configure` 创建新的 CMake 配置，`--build` 将新结果放到 `temp/build/native/`，保留已经验证的根目录 `build/`：

```bash
bash temp/build_native.sh --check
bash temp/build_native.sh --configure
bash temp/build_native.sh --build
```

默认文件布局要求：

- `.venv/bin/python` 能导入 `tokenizers`，并支持 Python 3.11+。
- `.runtime/models/Qwen3-8B/` 与 `.runtime/models/Qwen3-0.6B/` 保存原 HF 模型及 tokenizer。
- `.runtime/models/native-qwen3/` 保存已转换的模型、tokenizer 和 `conversion-Qwen--*.json` 来源记录。
- `.runtime/native-deps/nvidia/nccl/lib/` 保存 NCCL 动态库。
- `build/inference/spec_infer/spec_infer` 及相应 `libflexflow`、Legion/Realm 库已编译。

默认原生内存参数按这台 A800 配置：GPU framebuffer 50000 MB，两个 host pool 各 24000 MB。可分别通过 `ADASERVE_GPU_MEM_MB`、`ADASERVE_HOST_MEM_MB` 修改；这些只改变运行资源配置，不改变论文算法。

## 模型转换与独立 HF 复核

模型转换工具是 [temp/scripts/convert_qwen.py](temp/scripts/convert_qwen.py)，从迁移前已验证的工具保留，映射规则未改。它在 CPU 上将 safetensors 导出为原生引擎所需的 FP16 raw weights，并验证形状和 tokenizer ID。

原始权重已位于 `.runtime/models/Qwen3-8B/` 与 `.runtime/models/Qwen3-0.6B/` 时：

```bash
.venv/bin/python temp/scripts/convert_qwen.py \
  --source-root .runtime/models \
  --output-root .runtime/models/native-qwen3 \
  --offline Qwen/Qwen3-8B Qwen/Qwen3-0.6B
```

首次配置且允许下载时，去掉 `--offline`，工具会通过 Hugging Face 下载这两个模型。它需要 `torch`、`safetensors`、`huggingface_hub` 和 `tokenizers`。转换会写入指定输出目录；已配置服务器运行基础 pipeline 无需重复转换。

需要独立重跑 HF 参考时，使用 [temp/scripts/hf_qwen3_reference.py](temp/scripts/hf_qwen3_reference.py)。这是额外的 GPU 推理，不是基础 pipeline 的默认步骤；需要支持 Qwen3 的 Transformers（迁移环境使用 4.53.0）。下面命令创建独立目录、取得同一把 GPU 锁，保存输出与日志，并对固定 fixture 做完整 token 比较：

```bash
HF_RUN=$(mktemp -d "$PWD/temp/runs/hf-reference.XXXXXXXX")
flock "${ADASERVE_GPU_LOCK:-$PWD/../.gpu-validation.lock}" \
  .venv/bin/python temp/scripts/hf_qwen3_reference.py \
  --model "$PWD/.runtime/models/Qwen3-8B" \
  --output "$HF_RUN/reference.json" \
  --expected "$PWD/temp/fixtures/hf-qwen3-8b-reference.json" \
  >"$HF_RUN/hf.log" 2>&1
```

`reference.json` 中的 `reference_check.passed` 表示本次 HF 输出是否与固定参考完全一致（包括 EOS）。工具拒绝覆盖已有输出文件；它不修改默认 fixture，也不替代原生引擎验证。

## 已完成的验收

2026-12-12，在迁移后的独立目录运行了完整 pipeline，并用最终版验证器对该次原生日志做离线复核。可提交的精简证据见 [temp/validation-summary.json](temp/validation-summary.json)。

- 原生短 reference 通过；新 `.venv` 中独立运行的 HF 短参考也与 fixture 完整匹配。
- 正式三请求的 **19 项机器检查全部通过**，GUID 各不相同、各完成一次，生成 token 数为 **82 / 47 / 221**，全部由 EOS 结束。
- 本次 SLO 达成 **1/3**。这只是该配置、该次运行的观测值，不是性能提升证据。
- Reference、校准、正式三阶段分别约 **33.76 / 34.31 / 40.97 秒**，包含各次模型加载，不应作为纯 decode 性能。
- 离线复核确认 8B 配置和转换记录相符，并保存当前实际解析的 `libflexflow`、Legion、Realm 库哈希；没有为复核再跑 GPU 推理，也没有生成“人工审阅通过”记录。

服务器本地完整结果保存在 `temp/runs/20261212T021219.877240Z-isolated-migration-121c05ed/`；离线复核在 `temp/runs/20261212T021535.311215Z-offline-audit-50223cae/`。这些大体积日志不随 Git 提交，精简证据中保留结果与哈希。

## 从哪里开始读源码

1. `inference/spec_infer/spec_infer.cc`：读取模型、trace 与 SLO 配置，启动生成。
2. `src/runtime/request_manager.cc`：`serve_spec_infer` 串起草稿推测与大模型验证；`prepare_verify_batch_config` 调用 token 树选择。
3. 同一文件的 `prune_token_tree`、`add_tokens_toward_slo`、`add_tokens_toward_goodput`：按请求 SLO 分配预算，再使用剩余预算提高吞吐量。
4. `inference/models/llama.cc` 及 attention 相关实现：本次 Qwen3 的 head dimension、Q/K normalization 和权重加载适配。
5. `temp/scripts/pipeline.py`：从命令行到结果检查的一条完整学习路径。

本仓库的通过标准是“小规模原生链路与指定输入验证通过”。更换模型与硬件后，需要重新校准；复现论文的吞吐量、goodput 或 SLO 曲线仍需原论文规模的 workload、baseline 与完整实验设置。
