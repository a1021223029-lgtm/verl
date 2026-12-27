#!/usr/bin/env bash
# Container entry point for a single node of eight MI355X GPUs.
set -euo pipefail
export VERL_MLITE_HF_CONFIG_MODEL_TYPE=qwen4_moe
export VLLM_BATCH_INVARIANT=1 VLLM_ROCM_USE_AITER=0 VLLM_ROCM_MOE_PADDING=0
export VLLM_USE_V1=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 HYDRA_FULL_ERROR=1
export PYTHONPATH="/root/.cache/huggingface/modules:$PYTHONPATH"

actor=actor_rollout_ref.actor
rollout=actor_rollout_ref.rollout
exec python -u -m verl.trainer.main_ppo \
    'hydra.searchpath=[pkg://verl_mlite.config]' \
    actor@actor_rollout_ref.actor=mlite_actor \
    "~$actor.engine.grad_offload" \
    "$actor.engine.model_name=qwen4" \
    "$actor.engine.etp=1" \
    "+$actor.engine.impl_cfg.optimizer=fsdp2" \
    actor_rollout_ref.model.path=/weights \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.use_fused_kernels=False \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False critic.enable=False \
    data.train_files=/data/train.parquet data.val_files=/data/test.parquet \
    data.train_batch_size=8 data.max_prompt_length=512 data.max_response_length=256 \
    data.truncation=error data.filter_overlong_prompts=False data.shuffle=False \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    "$actor.optim.lr=1e-6" "$actor.ppo_mini_batch_size=8" "$actor.ppo_micro_batch_size_per_gpu=2" \
    "$actor.ppo_max_token_len_per_gpu=2048" "$actor.use_dynamic_bsz=True" "$actor.use_kl_loss=False" \
    "$actor.entropy_coeff=0" "$actor.loss_agg_mode=token-mean" \
    "$rollout.name=vllm" "$rollout.mode=async" "$rollout.tensor_model_parallel_size=1" "$rollout.n=4" \
    "$rollout.gpu_memory_utilization=0.34" "$rollout.max_num_seqs=16" "$rollout.max_model_len=1024" \
    "$rollout.max_num_batched_tokens=1024" "$rollout.enforce_eager=True" "$rollout.enable_prefix_caching=False" \
    "$rollout.free_cache_engine=False" "+$rollout.enable_sleep_mode=False" "$rollout.load_format=auto" \
    "+$rollout.engine_kwargs.vllm.language_model_only=True" \
    "+$rollout.engine_kwargs.vllm.compilation_config={custom_ops:[all],inductor_compile_config:{emulate_precision_casts:true}}" \
    "$rollout.agent.num_workers=4" "$rollout.checkpoint_engine.update_weights_bucket_megabytes=2048" \
    trainer.nnodes=1 trainer.n_gpus_per_node=8 trainer.total_epochs=1 trainer.total_training_steps="${STEPS:-2}" \
    trainer.project_name=qwen4-native trainer.experiment_name="sync${STEPS:-2}" 'trainer.logger=[console]' \
    trainer.val_before_train=False trainer.save_freq=-1 trainer.test_freq=-1 \
    trainer.resume_mode=disable trainer.default_local_dir=/out/checkpoints "$@"
