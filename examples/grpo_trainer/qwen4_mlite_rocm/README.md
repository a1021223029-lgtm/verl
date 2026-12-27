# Qwen4-35B-A3B 在 MI355X 上运行 verl GRPO

这份示例使用单机 8 张 MI355X。verl 原生 `main_ppo` 调度训练，mLite 用 FSDP2 更新文本模型，vLLM 每张卡部署一个 TP=1 的 rollout 副本。默认运行 2 步，关闭验证和保存，适合检查训练能否启动。

## 构建和检查

在有 Docker BuildKit 的 Linux 主机上执行。构建时需要访问 GitHub、Docker Hub、PyPI 和 AMD 软件源。

```bash
git clone --single-branch -b qwen4-mlite-rocm https://github.com/a1021223029-lgtm/verl.git
cd verl
export IMAGE=verl-qwen4:rocm
export EXAMPLE=examples/grpo_trainer/qwen4_mlite_rocm
docker build --network host -f docker/rocm/Dockerfile.rocm.qwen4 -t "$IMAGE" .
bash "$EXAMPLE/run.sh" --check
```

`--check` 调用 `python -m verl.trainer.main_ppo --cfg job`，不挂载 GPU。检查输出中的 `actor.engine.strategy=mlite`、`model_name=qwen4`、`impl_cfg.optimizer=fsdp2` 和 `rollout.name=vllm`。完整字段都在 `actor_rollout_ref` 下。

## 准备数据并运行

使用可信的本地 Hugging Face 检查点，脚本启用了 `trust_remote_code`。准备 verl 格式的 GSM8K `train.parquet` 和 `test.parquet`，可参考 [verl 的预处理脚本](../../data_preprocess/gsm8k.py)。训练集至少需要 `8 × (STEPS + 2)` 行，额外两批供预取，测试集至少需要 8 行。

```bash
export MODEL=/path/to/Qwen4-35B-A3B
export DATA=/path/to/gsm8k
export STEPS=2
bash "$EXAMPLE/run.sh" --check
bash "$EXAMPLE/run.sh"
```

- [run.sh](run.sh) 在宿主机启动容器。设置了 `MODEL` 和 `DATA` 后，检查模式也会准备输入副本。原始目录只读。为兼容 vLLM 0.34，在临时配置中将 Qwen4 MoE 的类型和架构名映射到 Qwen4 Exp。Parquet 副本去掉旧版 Hugging Face 的 schema 元数据。
- [train.sh](train.sh) 在容器里启动 GRPO。默认学习率为 `1e-6`，每步 8 道题，每题生成 4 个回答。训练用数据并行，TP、PP、CP、EP 均为 1。要跑 20 步可用 `STEPS=20 bash "$EXAMPLE/run.sh"`。
- 每次启动会输出一个独立目录，包含镜像信息、`main_ppo.log` 和输入副本。用 `OUTPUT_ROOT` 设置父目录，默认为 `/tmp`。训练时需要访问 `/dev/kfd`、`/dev/dri`，并为容器配置了 360 GiB 共享内存上限。

## 代码放在哪里

[Dockerfile](../../../docker/rocm/Dockerfile.rocm.qwen4) 使用按摘要固定的公开 vLLM ROCm v0.34.0 镜像，保留其中的编译扩展。[依赖约束](../../../docker/rocm/qwen4-constraints.txt) 固定 ROCm 二进制栈和 Transformer Engine 版本。

| 组件 | 版本 | 如何加载 |
| --- | --- | --- |
| verl | 基于 [d923393](https://github.com/verl-project/verl/commit/d92339322cda0a3aa4ee677287a7a69d362f7e11) | 当前 checkout 只读挂载到 `/work/verl` |
| Megatron-LM | [9c70e2f](https://github.com/a1021223029-lgtm/Megatron-LM/commit/9c70e2f54ed8bbeade3b48894a38cd8cc65f9a95) | 镜像内的 `/work/Megatron-LM` 包含 Qwen4 模型、ROCm 算子和 verl 插件 |
| vLLM | [8252263](https://github.com/a1021223029-lgtm/vllm/commit/8252263025c364e92ae56504c5f8d2d0804163b1) | fork 中的 `vllm/` 包与镜像内的原生扩展一起使用 |

`PYTHONPATH` 让 Python 找到 `experimental/lite/examples/verl/verl_mlite`。启动时 Hydra 通过 `pkg://verl_mlite.config` 选择 `actor/mlite_actor.yaml`，再由它加载 `engine/mlite.yaml`。训练引擎据此找到 [Qwen4 的 protocol.py](https://github.com/a1021223029-lgtm/Megatron-LM/blob/9c70e2f54ed8bbeade3b48894a38cd8cc65f9a95/experimental/lite/megatron/lite/model/qwen4/lite/protocol.py)。

## 本次验证范围

| 检查 | 结果 |
| --- | --- |
| Docker BuildKit 构建、vLLM 源码比对和 `vllm._C` 导入 | 通过，核对了 3,394 个 Python、CUDA 源码和 Markdown 文件 |
| `bash -n` 和原生 `main_ppo --cfg job` | 通过，默认 2 步。设置 20 步时与之前 20 步脚本生成的 Hydra 配置一致 |
| 输入和引擎检查 | 通过，176 行训练样本和 8 行测试样本值一致，成功解析到 `MegatronLiteEngine` 和 Qwen4 的 `lite.protocol` |
| CPU 初始化与 HF 权重读写 | 33 个真实权重分片的 971 个参数形状匹配。两层小模型在模拟 GPU 初始化后保存再加载，59 个参数和冻结 PLE 表一致 |
| mLite 的 `experimental/lite/tests/unit/model/test_hf_save_protocol_contract.py` | 16 项通过 |

本次验证未挂载 GPU。新镜像的 GPU 训练、权重同步与数值一致性尚未复测。
