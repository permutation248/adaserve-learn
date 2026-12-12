# 本机原生引擎构建

当前 `/root/autodl-tmp/adaserve/build/inference/spec_infer/spec_infer` 是已跑通版本迁移后的二进制。日常三请求验证直接运行 `bash temp/run_pipeline.sh`，无需重新编译。

迁移前的 CMake cache 包含旧目录；不要在原 `build` 目录继续增量构建。下面的入口始终把新的配置和编译输出放到 `temp/build/native`，保留原有可用二进制。

```bash
cd /root/autodl-tmp/adaserve

# 仅检查本机已准备的编译依赖；默认行为也是 --check。
bash temp/build_native.sh --check

# 只生成新的 CMake 构建系统，不编译引擎。
bash temp/build_native.sh --configure

# 需要修改并重新编译源码时使用；默认最多 4 个编译任务。
bash temp/build_native.sh --build

# 验收新构建，保留旧 build 作为回退。
ADASERVE_BINARY="$PWD/temp/build/native/inference/spec_infer/spec_infer" \
  bash temp/run_pipeline.sh
```

`ADASERVE_JOBS` 可调整并行任务数；`ADASERVE_BUILD_DIR` 可指定另一个新构建目录。脚本拒绝把新构建目录设为保留的根目录 `build`。新二进制未经 pipeline 验收前，不应替代原有可用版本。

## 本机依赖位置

| 内容 | 当前目录或版本 |
|---|---|
| Python 构建/测试环境 | `.venv`；Python 3.12，复用主机 PyTorch 2.3.0+cu121 |
| CUDA | `/usr/local/cuda`，12.1.105，SM80 |
| C++ 编译器 | 系统 GCC/G++ 11.4.0 |
| cuDNN | Python 环境可见的 `nvidia.cudnn`，cuDNN 8；可用 `CUDNN_ROOT` 覆盖 |
| NCCL | `.runtime/native-deps/nvidia/nccl`，2.26.2 |
| Rust | `.runtime/rustup`，1.82.0；代理程序和 crates 缓存位于 `.runtime/cargo` |
| RAFT 安装头文件 | `deps/raft/cpp/build/install` |
| 其他头文件与 CMake 包 | `.runtime/third-party`，固定版本见 `dependency-manifest.json` |
| tokenizer Rust 依赖锁 | `temp/Cargo.lock`，其中 `unicode-segmentation` 固定为 1.12.0 |

脚本从自身位置推导仓库根目录，不依赖旧 `ai-infra` 路径。`CARGO_HOME` 和 `RUSTUP_HOME` 都指向项目内目录，默认离线使用已缓存的 crates；确实需要取回缺失 crates 时可显式设置 `CARGO_NET_OFFLINE=false`。

原版构建保留 `-UNDEBUG`，因为旧实现部分断言表达式包含必需的操作；本脚本沿用该配置。Qwen3 扩展只验收单 GPU、FP16、无 offload 的草稿与树验证路径。

## 从 Git 获取源码后的准备范围

```bash
git clone --recurse-submodules https://github.com/permutation248/adaserve-learn.git
cd adaserve-learn
```

Git 保存源码、子模块版本、测试脚本和上述依赖锁；不会保存 `.venv`、`.runtime`、模型权重或编译产物。因此 `build_native.sh` 是**已准备环境的构建入口**，不是空白机器的一键安装器。迁移后的 A800 已具备表中全部依赖。新机器需要按 `dependency-manifest.json` 准备相同版本、建立 Python 环境并准备 RAFT 的安装头文件，再执行 `--check`。Python 辅助包版本在 `requirements.txt`，其中不包含主机 CUDA、cuDNN、NCCL 和 PyTorch。

本次迁移只执行了依赖检查和新目录 CMake 配置验证，没有重新进行完整引擎编译；运行验收使用保留并修正动态库路径的已跑通二进制。配置日志在 `temp/build/native/configure.log`，完整编译时日志写入同目录的 `build.log`。
