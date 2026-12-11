"""Launch one epoch of Qwen3.8-27B text SFT on the four devices in container.py."""

import sys
from pathlib import Path
from shlex import quote

import torch

from miles.utils.external_utils.command_utils import ExecuteTrainConfig

ROOT = Path("/mnt/shared/yaokl")
RUN = ROOT / "qwen38-sft"
MODEL = "/mnt/shared/models/Qwen3.8-27B"


def main(attempt, experiment=RUN, mode="legacy"):
    assert torch.cuda.device_count() == 4, "Expected four GPUs in the training container"
    experiment = Path(experiment)
    data = experiment / "data.jsonl"
    if experiment == RUN or not data.is_symlink():
        data = ROOT / "data/train.keep.1000000.jsonl"
    checkpoint = quote(str(experiment / "checkpoints"))
    resume_arg = "--exit-on-missing-checkpoint " if mode == "resume" else ""
    config = ExecuteTrainConfig(output_dir=str(experiment), graceful_ray_stop=True)
    config.create_backend().execute_train(
        train_script="train.py",
        megatron_model_type="qwen3.8-27B",
        num_gpus_per_node=4,
        job_lifetime="launcher",
        train_args=(
            f"--hf-checkpoint {MODEL} --ref-load {MODEL} --megatron-to-hf-mode raw "
            f"--load {checkpoint} --save {checkpoint} {resume_arg}--save-interval 100 "
            "--keep-recent-checkpoints 2 --keep-checkpoint-every 10000 "
            f"--prompt-data {quote(str(data))} --input-key messages "
            "--data-source-path experiments.qwen38_sft.data_source.IndexedDataSource "
            "--rollout-function-path miles.rollout.sft_rollout.generate_rollout "
            "--loss-mask-type qwen3_chat_template --rollout-shuffle --num-epoch 1 "
            "--rollout-batch-size 4 --n-samples-per-prompt 1 --global-batch-size 4 "
            "--loss-type sft_loss --calculate-per-token-loss --disable-compute-advantages-and-returns "
            "--debug-train-only --num-gpus-per-node 4 --actor-num-nodes 1 --actor-num-gpus-per-node 4 "
            "--tensor-model-parallel-size 4 --sequence-parallel --seq-length 262144 "
            "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
            "--micro-batch-size 1 --optimizer adam --lr 1e-5 --lr-decay-style constant "
            "--log-probs-backend fused_lm_head --log-probs-chunk-size 1024 "
            "--weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 "
            "--use-precision-aware-optimizer --main-params-dtype fp32 --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16 "
            "--chunked-optimizer-state-offload --optimizer-state-offload-fraction 1.0 "
            "--optimizer-state-offload-chunk-size-mb 256 --grad-reduce-in-bf16 "
            "--attention-dropout 0 --hidden-dropout 0 --attention-backend auto --use-tensorboard"
        ),
        extra_env_vars={
            "TENSORBOARD_DIR": str(RUN / "tensorboard" / attempt),
            "NCCL_NVLS_ENABLE": "0",
            "PYTORCH_ALLOC_CONF": "pinned_max_cached_size_mb:4",
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
