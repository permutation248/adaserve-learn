# AdaServe：从运行入口到论文算法的源码阅读指南

本文沿着当前服务器实际运行的路径阅读源码，区分测试脚本、作者算法和 Qwen3 适配。阅读基准为本仓库提交 `fa11e5a1a5448d589c53f4f7a7adfb86dce269f4`，下文源码链接固定到该版本，避免后续改动导致行号漂移。

运行证据来自服务器的 `temp/runs/20261212T022048.516655Z-pipeline-7c88ae96/`。日志、模型和二进制留在服务器，不提交 Git；本文收录必要的结果与解释。

## 1. SLO 是什么，这次的 1/3 又代表什么

**SLO = Service Level Objective，服务水平目标。** 在这条 AdaServe 路径中，它具体约束请求的**平均每个生成 token 的 decode 时间**，单位是 `ms/token`。TPOT（Time Per Output Token）是对应的耗时指标：越低，生成越快。

例如目标是 `20 ms/token`，生成 100 个计数内的 token 时，允许的累计 decode 时间就是 2000 ms。三个请求可以有不同目标；AdaServe 据此决定把有限的验证 token 预算分给谁。

当前输入里的 `slo_ratio` 为正数时：

```text
每 token 时间目标 Sᵢ = slo_ratioᵢ × baseline_latency_ms
允许累计 decode 时间 = Sᵢ × decode_length
```

定义在 [get_slo_constraint / get_request_expected_latency][slo]；`decode_length = tokens.size() - llm_prefill_len`，见 [Request::decode_length][decode-length]。

本轮校准参考值为 **19.296 ms**，得到：

| 请求 | slo_ratio | 目标 ms/token | 日志 TPOT ms/token | 正文 token 数 | SLO 计数 | 达标 |
|---|---:|---:|---:|---:|---:|---|
| 解释 KV cache | 0.5 | 9.648 | 37.668 | 82 | 83 | 否 |
| 编写 clamp | 1.0 | 19.296 | 38.383 | 47 | 48 | 否 |
| 解释 speculative decoding | 2.0 | 38.592 | 37.258 | 221 | 222 | 是 |

所以 `attained_requests: 1`、`completed_requests: 3` 的意思是：三条均生成完成，其中一条满足设置的时间目标，达成率为 33.33%。`0.5 / 1 / 2` 是倍率，**不是秒数**；倍率越小，要求越严格。

这里有四个与读代码直接相关的细节：

1. **计时并非用户提交到收到完整回复的端到端时间。** 等待队列时间和先前的 LLM prefill 不计入 decode 时间；在准备首次 SSM batch 时开始计时，所以后续 SSM prefill、draft、选择、验证及运行开销会计入。见 [start_decoding_time 设置位置][decode-start]。
2. **这条活跃路径在请求完成时判定累计平均是否满足目标。** `update_llm_verify_results` 每轮算耗时，但在 EOS 或长度终止分支才调用 `request_update_attainment`。不能因为后者用了 `&=` 就解释成“任何一轮超时都会永久失败”。见 [完成分支][finish-slo]。
3. 内部 token 列表保留终止 EOS，对外输出副本去掉 EOS，所以本轮正文 `82/47/221` 对应 SLO 分母 `83/48/222`。见 [输出清理][cleanup]。日志 TPOT 用 cleanup 时刻，布尔判定用稍早采集的时刻，二者可能有少量差别。
4. **19.296 ms 来自小型测试的 target verification 耗时中位数，不是独立运行自回归模型测得的 baseline。** 校准把样本按 128-token 档归类，本轮 128 档有 59 个样本，256 档线性外推。它用于基本流程验证，不能直接据此复现论文的性能结论。实现见 [calibrate][calibrate]。

`machine_status: passed` 表示测试脚本的运行与事件检查通过。脚本明确把 SLO 达成率作为观测结果，不作为这次基本 pipeline 的通过门槛。

## 2. 先分清三层代码的来源

```text
论文实验包装：AdaServe-Artifact-Evaluation
  └─ adaserve 子模块 → FlexFlow Serve 固定提交 7f07ba2
      ├─ C++ 请求管理、AdaServe 树选择与预算分配
      ├─ 模型图、Legion 执行、CUDA attention 和 KV cache
      └─ 当前学习仓库：保留上述代码，加入 Qwen3 适配和观测日志
          └─ temp/：我们自己的运行、校准、检查与阅读材料
```

作者把 AdaServe 实现在 FlexFlow Serve 内，原项目仍保留 `FlexFlow`、`SpecInfer` 等命名。固定子模块中已经有下面分析的 SLO 算法。本仓库将引擎源码放在根目录，使已有 Qwen3 补丁直接受 Git 管理；目录整理没有重写调度算法。

| 层 | 当前目录 | 作用 |
|---|---|---|
| 作者论文算法 | `src/runtime/request_manager.cc` | 状态推进、候选树、SLO 分配、全局剩余预算分配 |
| 作者复用和扩展的运行系统 | `inference/`、`src/ops/`、`src/runtime/`、`deps/` | 构造模型、执行 GPU 算子、维护 KV cache、树验证 |
| 本地移植与观测 | Qwen3 模型适配、Q/K normalization、事件日志补丁 | 让现有算法在这组 Qwen3 模型上运行并留下证据 |
| 我们的测试流程 | `temp/run_pipeline.sh`、`temp/scripts/pipeline.py` | 准备输入、启动原生程序、校准耗时、检查输出 |
| 原始论文实验参考 | `paper-artifact/` | 上游 Docker、实验脚本与论文 |

来源与补丁记录在 [provenance/upstream.json](provenance/upstream.json) 和 [provenance/qwen3-native.patch](provenance/qwen3-native.patch)。论文原文见[作者仓库中的 PDF][paper]，重点读 §4.1–4.3、Algorithm 1/2、§5.2。

## 3. 外层 pipeline：一次命令为何启动三次引擎

入口：

```bash
cd /root/autodl-tmp/adaserve
bash temp/run_pipeline.sh
```

```mermaid
flowchart TD
  A[run_pipeline.sh] --> B[pipeline.py main：环境检查、建立运行目录、取得 GPU 锁]
  B --> C[Reference：一个短输入，生成上限 8]
  C --> D[与已保存的 HF greedy token 序列比较]
  D --> E[Calibration：三个输入，生成上限 64]
  E --> F[从事件耗时构建延迟表]
  F --> G[Final：三个输入，生成上限 256]
  G --> H[检查事件、完成状态、EOS；汇总 SLO 观测结果]
```

沿这些函数读即可：

| 阅读顺序 | 源码 | 需要看懂的事情 |
|---|---|---|
| 1 | [run_pipeline.sh][shell] | 从脚本位置定位项目，选择 `.venv/bin/python`，调用 `pipeline.py pipeline` |
| 2 | [pipeline.py: main][harness-main] | 建立唯一运行目录、取得 GPU 锁、依次组织三阶段，异常写入 summary |
| 3 | [preflight][preflight] / [prepare_inputs][inputs] | 核对模型、动态库和 tokenizer，保存实际输入与 token ID |
| 4 | [native_command][command] | 组装原生二进制及完整参数；目标是 Qwen3-8B，草稿是 Qwen3-0.6B |
| 5 | [run_native][run-native] | 启动原生进程，将命令、日志、退出码、耗时写到本阶段目录 |
| 6 | [calibrate][calibrate] | 从 calibration 的事件取中位数，得到 final 使用的延迟表 |
| 7 | [check_reference][check-reference] / [check_three][check-three] | 核对短参考和三请求结果，保留实际达成率 |

Reference、Calibration、Final 各自是一个新的原生进程，分别加载模型。它们是测试组织方式，**不是论文算法内部的三步**。默认 reference 对照的是已保存的 HF fixture，本命令不重新执行 Hugging Face。

## 4. 内层 pipeline：真正从 main 到生成输出

原生程序为 `build/inference/spec_infer/spec_infer`。命名中的 `spec_infer` 不代表只实现了旧 SpecInfer；具体执行哪种策略，要继续追踪调用的请求管理函数。

```mermaid
flowchart TD
  A[cpp_driver.cc main：启动 Legion] --> B[spec_infer.cc top_level_task：参数、两套模型、请求 trace]
  B --> C[后台编译模型、加载权重、初始化与图捕获]
  C --> D[请求入队及分块 prefill]
  D --> E[小模型生成候选 token 树]
  E --> F[按每个请求 SLO 选择候选节点]
  F --> G[跨请求分配剩余验证预算]
  G --> H[大模型并行验证选中的树]
  H --> I[接受匹配路径、追加目标 token、更新 KV cache 和耗时]
  I --> J{EOS 或长度上限？}
  J -- 否 --> E
  J -- 是 --> K[完成请求、记录 SLO、返回并写出结果]
```

图按逻辑顺序展示；实际由 Legion task / Future 串联，并在 batch 中穿插新请求的 chunked prefill。

| 步骤 | 活跃源码入口 | 输入 → 输出，以及作用 |
|---|---|---|
| 启动运行系统 | [cpp_driver.cc: main][cpp-main] | 注册顶层任务、内部任务和 mapper，再执行 `Runtime::start` |
| 解释命令与模型 | [spec_infer.cc: top_level_task][top-level] | 参数、模型配置 → RequestManager 配置；目标模型用 `TREE_VERIFY_MODE`，草稿模型用 `TREE_SEARCH_MODE` |
| 建立后台服务 | [start_background_server][background-start] → [background_serving_task][background-task] → [serve_spec_infer][serve] | 编译模型图、分配 buffer、加载权重、初始化算子、捕获执行图；启动推理循环 |
| 送入请求 | [FFModel::generate][generate] → [register_new_request][register] | trace 中的 prompt、SLO、到达时间 → tokenized Request、等待队列和结果 Future |
| 推进状态 | [get_next_batch_config][next-batch] → [update_inference_results][update-results] / [prepare_next_batch][prepare-next] | 消费上一轮推理结果，决定下一批是 `SSM_SPEC` 还是 `LLM_VERIFY`，同时处理 prefill |
| 草稿第一步与后续步 | [prepare_first_spec_batch_config][first-draft] / [prepare_next_spec_batch_config][next-draft] | 请求状态、已接受 token 和 KV 位置 → 小模型本步的 BatchConfig |
| 累积候选树 | [update_ssm_inference_results][update-ssm] → [add_tokens_to_spec_token_tree][candidate-tree] | 小模型 token ID 与概率 → 带父指针、路径分数的候选树与优先队列 |
| 决定验证子集 | [prepare_verify_batch_config][prepare-verify] → [prune_token_tree][prune] | 候选树、SLO、耗时与预算 → `included=true` 的节点；打包树 attention mask 与 KV 提交信息 |
| 执行模型 | [InferenceManager::inference][inference] | BatchConfig → 模型各层算子 → GPU 推理结果；同一个执行入口服务草稿模型和目标模型 |
| 验证并更新请求 | [update_llm_verify_results][update-llm] → [get_verify_results_greedy][verify-greedy] | 目标模型结果与候选树 → 接受路径、目标模型补充 token、KV 提交记录、累计耗时 |
| 返回最终文本 | [request_complete_clean_up][cleanup] → `FFModel::generate` 返回 | 完成标记、去掉输出中的 prompt/EOS、唤醒 Future；[top_level_task 写结果][write-output] |

`serve_spec_infer` 中的实际循环会安排多次小模型 inference，再安排一次大模型 inference。外层按配置的最大深度安排槽位；若本轮自适应深度更小，后续小模型槽位可以得到空 batch。因此“配置 max depth=3”不等于每轮真的生成三层草稿。

### 阅读过程中最重要的数据结构

| 数据结构 | 位置 | 记住什么 |
|---|---|---|
| `Request` | [request_manager.h:120][request-type] | 请求 GUID、prompt/生成 token、SLO 倍率、累计 decode 时间、KV 长度、候选树 |
| `TokenTreeNode` | [request_manager.h:62][node-type] | token ID、父节点位置、`log_accumulated_prob`、是否选中 `included` |
| `TokenTree` | [request_manager.h:101][tree-type] | 按深度分层保存候选节点 |
| `BatchConfig` | [batch_config.h:34][batch-type] | 本次 GPU 推理实际处理哪些 token、属于哪些请求、attention mask 和提交位置 |
| `InferenceResult` | [batch_config.h:169][result-type] | 模型计算返回的 token ID 与概率，供调度器更新树或验证结果 |

**候选树不等于验证树。** 小模型先生成候选，AdaServe 再标记其中哪些节点值得交给大模型。这一步选择就是理解论文的关键。

## 5. 算法创新具体在哪些函数

### 5.1 候选生成：路径概率 + 有限 beam tree

重点读 [add_tokens_to_spec_token_tree][candidate-tree]。每个新节点的分数为：

```text
log_path_probability(child)
    = log_path_probability(parent) + log(draft_conditional_probability(child))
```

转换回普通概率就是沿根到节点的条件概率乘积。小模型每一层会汇总候选，保留**这一整层最高的 w 个节点**；不是每个父节点都再保留 w 个，因此候选规模约为 `1 + d × w`，不是 `w^d`。

论文用这些路径概率近似节点被接受的概率，以“节点概率之和”估计一棵树能带来的接受进展。真实接受结果仍由目标模型决定，draft 概率不是接受保证。

### 5.2 核心一：先根据 SLO 计算每个请求需要多少进展

先看 [get_num_spec_prefill_tokens_in_batch][root-budget]，它以 token 数为单位切分 speculation 与 prefill 的验证预算；未用完的 speculation 预算还可以回给 prefill。

然后重点读 [prune_token_tree][prune]。它先扣除每个 decoding 请求的根节点预算，再查表估计本轮验证耗时，并结合当前草稿深度估计 draft 耗时。

用下列符号对照实际实现：

- `Sᵢ`：请求 i 的目标 ms/token。
- `Lᵢ`：已经消耗的 decode 时间。
- `Oᵢ`：已经计入的 decode token 数。
- `T`：估计的本轮 draft 时间 + target verification 时间。
- `d`：本轮候选树深度；实现中的修正系数为 `c=1.1`。

```text
Aᵢ = min(d + 1, max(1, c × (Lᵢ + T) / Sᵢ − Oᵢ))
```

直觉是：到下一轮结束时，为满足累计平均目标，该请求应当生成多少 token；减去已经生成的，得到这轮需要争取的进展。相同耗时下，目标更严格或此前落后更多的请求通常需要更大的 Aᵢ。

代码按 Aᵢ 从大到小处理请求，然后调用 `add_tokens_toward_slo`。**这里同时考虑了 SLO 和当前进度，不是只按请求到达顺序，也不是只给每条请求相同大小的树。**

论文 Eq.2 的理想表达是 `(Lᵢ + T) / Sᵢ − Oᵢ`；截断到深度上限对应实际算法。`1.1` 修正和下限 `1` 是这份作者实现的具体处理，不能当作论文公式原样照搬。

### 5.3 核心二：每请求的 SLO 阶段选择

重点读 [add_tokens_toward_slo][toward-slo]：

```text
expected_progress = 1             # 根节点已包含，按算法计数从 1 开始
while 还有总预算、没达到单请求上限、expected_progress < Aᵢ:
    从该请求队列取路径概率最高的节点
    如果路径概率 < 0.04：停止
    标记 included = true
    expected_progress += 路径概率
    总预算减 1
```

例如选中三个额外节点，路径概率分别为 `0.8 / 0.5 / 0.4`，累计期望进展是 `1+0.8+0.5+0.4=2.7`，而消耗的总验证节点数是根节点加这三个节点，即 4。**期望进展和实际选择了多少 token 是两种量。**

本实现 SLO 阶段单请求上限约为 `int(1.2 × max_tokens_per_batch / decoding请求数)`，避免一个请求在这一阶段吃掉全部预算。此上限不约束后续全局剩余预算阶段。

### 5.4 核心三：剩余预算跨请求分配

重点读 [add_tokens_toward_goodput][toward-goodput]。把每个请求剩余候选中最高概率的节点放入一个全局最大堆，每次取全局最高的，标记选中，再补入同一请求的下一个候选。

目的：先争取各请求达到自己的进度目标，再把剩余计算用在预计能产生更多有效输出的候选上。实际代码在 `prob < 0.02 && remaining_budget % 32 == 0` 时也会提前停止，所以并不保证把所有预算用满。

这两个阶段合在一起，就是论文 Algorithm 2 在当前代码中的主要落点：

```text
prune_token_tree
  ├─ 估算 Aᵢ，按 Aᵢ 降序排列请求
  ├─ add_tokens_toward_slo      每请求先争取达到 SLO 所需的期望进展
  └─ add_tokens_toward_goodput  跨请求分配剩余验证预算
```

论文的最优性结论针对理想候选空间、概率已知和期望约束等条件。工程实现使用有限候选树、draft 概率近似和具体阈值，不能把它理解成每次运行都保证 SLO 达标或全局最优。

### 5.5 系统配套：随活跃请求数调整候选树形

[update_token_tree_depth][tree-depth] 调深度，[add_tokens_to_spec_token_tree][candidate-tree] 调宽度。令 `n` 为正在 decoding 的活跃请求数，不含正在 prefill 的请求；对于 `n>0` 的解码批次，当前实现近似写成：

```text
d = clamp(floor(spec_batch_size / (n + 32)) − 1, min_depth, max_depth)
w = clamp(floor(max_tokens_per_ssm_spec_batch / n) − 1, 1, max_width)
```

更多请求竞争预算时，候选树可以变浅、变窄；少量请求时，可分配更大的候选树。论文 §5.2 还解释了与 CUDA graph 形状复用的配合。预算是配置和 profiling 的结果，不是每轮查询剩余显存后直接决定。

**本轮只能验证该路径执行过。** 测试参数为 `spec_batch_size=128`、SSM speculation 预算 128、`min_depth=2`、`max_depth=3`、`max_width=3`；在 `n=1..3` 时公式一直得到 `d=2、w=3`。因此三请求 smoke 不足以展示动态深宽的变化或它对吞吐的贡献。

## 6. 目标模型到底“验证”什么，CUDA 在哪里

本次默认路径读 [get_verify_results_greedy][verify-greedy]：从已接受的根出发，检查选中的草稿 token 是否等于**目标模型在其父位置预测的 token ID**。匹配才能继续沿路径接受；本层没有匹配候选或遇到 EOS 时停止。若尚未接受 EOS，则追加目标模型在最后接受位置预测的补充 token；若已接受 EOS，不再追加。

这里验证的是 token 预测的一致性，**不是给文本事实或推理质量打分**。列表中的原有根、接受的草稿 token、补充 token 也不能全部当作本轮新接受的草稿 token 计数。

然后 [update_llm_verify_results][update-llm] 更新请求的 token、KV 提交信息、下一轮根和 decode 耗时；遇到完成条件就清理并返回结果。

若要从调度继续追到 GPU：

```text
InferenceManager::inference
  → 模型各层 Op::inference / Legion task
  → 草稿：SpecIncMultiHeadSelfAttention
  → 验证：TreeIncMultiHeadSelfAttention
  → 对应 .cu 的 inference kernel、tree attention 与 KV cache 操作
```

- 草稿 attention：[spec_inc_multihead_self_attention.cc:713][draft-op] → [.cu:199][draft-cuda]。
- 树验证 attention：[tree_inc_multihead_self_attention.cc:764][verify-op] → [.cu:293][verify-cuda]。
- 本次 Qwen3 支持中的 [qk_head_norm.cuh][qk-norm] 与模型 head dimension / 权重适配属于移植工作。它们让 Qwen3 的 attention 计算正确运行；**AdaServe 的 SLO 分配创新主要在请求管理器，不在这些 Qwen3 补丁中。**

当前 Qwen3 适配明确支持 draft 与 tree-verify 模式，普通 `INC_DECODING_MODE` 对 Qwen3 有断言阻止，见 [llama.cc:98–150][qwen-modes]。本轮验证范围是 Qwen3-8B + 0.6B、FP16、greedy、单 GPU。

树验证、KV 管理和小模型草稿机制建立在既有 speculative decoding 系统之上；阅读论文贡献时，应重点抓住“按 SLO 定制验证树并分配共享预算”，同时理解它如何与底层执行系统连接。

## 7. 用本轮结果把源码和日志对起来

目录：`temp/runs/20261212T022048.516655Z-pipeline-7c88ae96/`。

| 证据 | 本轮结果 | 可以说明什么 |
|---|---|---|
| 顶层 `summary.json` | `machine_status=passed`，19 项检查通过 | 基本流程检查通过 |
| `reference/summary.json` | 短输入与固定 HF greedy token 序列一致 | 该输入上的原生输出检查通过 |
| `final/events.json` 中的 draft 事件 | 385 次 | 草稿路径被执行 |
| 树选择 / target verification / 剩余预算事件 | 各 193 次 | 选择后交给目标模型验证的循环被执行 |
| SLO 分配 / verified commit 事件 | 各 294 次 | 多请求参与了分配与 token 提交；事件次数不等于 token 数 |
| 完成事件与 `final/requests.json` | 3 个不同请求均 EOS 完成 | 本轮生成正常结束 |
| `final/summary.json` | SLO `1/3` | 这套目标和计时方式下，一条请求达标 |
| 三阶段进程耗时 | 约 31.90 / 35.51 / 40.87 秒 | 含各阶段启动和加载；不能当成模型纯 decode 延迟 |

在服务器上可以只读检查：

```bash
cd /root/autodl-tmp/adaserve
ADASERVE_RUN=temp/runs/20261212T022048.516655Z-pipeline-7c88ae96
cat "$ADASERVE_RUN/summary.json"
cat "$ADASERVE_RUN/calibrated_latency.json"
cat "$ADASERVE_RUN/final/generated_outputs.md"
grep -nE 'Registered as request|Decoding Steps:|^Request [0-9]+:|ttft_per_request_ms|tpot_per_request_ms|all_tpots_by_slo_ms|latency_per_request_ms|slo_attainment' "$ADASERVE_RUN/final/native.log"
```

原生日志中，三条注册阈值在约 948 / 958 / 969 行，decode 长度在约 59809–59811 行，TPOT 在约 59818–59823 行，总达成率在约 60030–60031 行。这些行号只针对本文这次运行。

## 8. 建议的源码阅读顺序

1. **看输入和输出**：`fixtures/three_requests.json`、本轮 `final/command.json`、`requests.json`，先知道当前在运行什么。
2. **走通入口**：`run_pipeline.sh` → `pipeline.py:main/native_command` → `cpp_driver.cc:main` → `spec_infer.cc:top_level_task`。
3. **理解状态与数据**：`Request / TokenTree / BatchConfig` → `serve_spec_infer` → 活跃的 `get_next_batch_config`、`update_inference_results`、`prepare_next_batch`。
4. **集中读论文算法**：`prune_token_tree` → `add_tokens_toward_slo` → `add_tokens_toward_goodput`，再倒回候选生成和自适应深宽。
5. **闭合验证循环**：`get_verify_results_greedy` → `update_llm_verify_results` → `request_complete_clean_up`。
6. **需要性能细节时再下钻**：`InferenceManager::inference`、tree attention、KV cache、CUDA graph，以及 Qwen3 移植补丁。

源码保留了较长的旧实现注释块。尤其不要把被 `/* ... */` 包住的旧 `update_inference_results`、deprecated tree 函数，或默认不启用的 equal-tree 分支，当成这次运行路径。**以调用链和当前参数为准，而不是只按函数名搜索到第一处就停止。**

如果以后比较算法效果，可以在 `temp/` 增加实验，分别观察：修改 `slo_ratio` 后的预算分配、增大并发后树深宽是否变化、与固定树或独立自回归 baseline 的对比。需要分别记录吞吐、延迟分布和达成率；当前三个样例是进入这些实验前的基本功能验证。

[paper]: https://github.com/zikun-li/AdaServe-Artifact-Evaluation/blob/dbae1c30319f70c73b0f512ba2e5710003382786/AdaServe-EuroSys.pdf
[slo]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L522
[decode-length]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L97
[decode-start]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L2030
[finish-slo]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L2501
[cleanup]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L1023
[calibrate]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/temp/scripts/pipeline.py#L439
[shell]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/temp/run_pipeline.sh#L1
[harness-main]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/temp/scripts/pipeline.py#L484
[preflight]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/temp/scripts/pipeline.py#L126
[inputs]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/temp/scripts/pipeline.py#L185
[command]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/temp/scripts/pipeline.py#L217
[run-native]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/temp/scripts/pipeline.py#L247
[check-reference]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/temp/scripts/pipeline.py#L312
[check-three]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/temp/scripts/pipeline.py#L353
[cpp-main]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/cpp_driver.cc#L26
[top-level]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/inference/spec_infer/spec_infer.cc#L468
[background-start]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L3067
[background-task]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L3089
[serve]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L3176
[generate]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L3030
[register]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L653
[next-batch]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L838
[update-results]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L1335
[prepare-next]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L1514
[first-draft]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L1970
[next-draft]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L2112
[update-ssm]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L2590
[candidate-tree]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L4052
[prepare-verify]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L2202
[prune]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L4260
[inference]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/inference_manager.cc#L322
[update-llm]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L2434
[verify-greedy]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L2872
[write-output]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/inference/spec_infer/spec_infer.cc#L784
[request-type]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/include/flexflow/request_manager.h#L120
[node-type]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/include/flexflow/request_manager.h#L62
[tree-type]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/include/flexflow/request_manager.h#L101
[batch-type]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/include/flexflow/batch_config.h#L34
[result-type]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/include/flexflow/batch_config.h#L169
[root-budget]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L959
[toward-slo]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L4557
[toward-goodput]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L4678
[tree-depth]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/runtime/request_manager.cc#L1185
[draft-op]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/ops/spec_inc_multihead_self_attention.cc#L713
[draft-cuda]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/ops/spec_inc_multihead_self_attention.cu#L199
[verify-op]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/ops/tree_inc_multihead_self_attention.cc#L764
[verify-cuda]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/src/ops/tree_inc_multihead_self_attention.cu#L293
[qk-norm]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/include/flexflow/ops/kernels/qk_head_norm.cuh#L1
[qwen-modes]: https://github.com/permutation248/adaserve-learn/blob/fa11e5a1a5448d589c53f4f7a7adfb86dce269f4/inference/models/llama.cc#L98
