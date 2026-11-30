from pathlib import Path

import torch.distributed as dist
import wandb
from transformers import TrainerCallback


class WandbCheckpointBackup(TrainerCallback):
    def __init__(self, every_steps=500):
        if every_steps <= 0:
            raise ValueError("every_steps must be greater than zero.")

        self.every_steps = every_steps

    def on_save(self, args, state, control, **kwargs):
        if state.global_step % self.every_steps != 0:
            return control

        distributed = (
            dist.is_available()
            and dist.is_initialized()
        )

        # Both GPUs must finish writing their checkpoint files.
        if distributed:
            dist.barrier()

        error = None

        # Only the main process uploads to W&B.
        if state.is_world_process_zero:
            try:
                self.upload_checkpoint(args, state, distributed)
            except Exception as exception:
                error = (
                    "Checkpoint backup failed: "
                    f"{type(exception).__name__}: {exception}"
                )

        # Other processes wait here until the upload finishes.
        # Share any failure so all processes stop consistently.
        if distributed:
            result = [error]
            dist.broadcast_object_list(result, src=0)
            error = result[0]

        if error is not None:
            raise RuntimeError(error)

        return control

    def upload_checkpoint(self, args, state, distributed):
        if wandb.run is None:
            raise RuntimeError(
                "W&B must be initialized on the main process."
            )

        checkpoint = (
            Path(args.output_dir)
            / f"checkpoint-{state.global_step}"
        )

        world_size = (
            dist.get_world_size()
            if distributed
            else 1
        )

        required_files = [
            "adapter_config.json",
            "adapter_model.safetensors",
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
        ]

        if args.fp16:
            required_files.append("scaler.pt")

        # Single-GPU and multi-GPU checkpoints use different names.
        if world_size > 1:
            for rank in range(world_size):
                required_files.append(
                    f"rng_state_{rank}.pth"
                )
        else:
            required_files.append("rng_state.pth")

        for name in required_files:
            file = checkpoint / name

            if not file.is_file() or file.stat().st_size == 0:
                raise RuntimeError(
                    f"Missing or empty checkpoint file: {file}"
                )

        artifact = wandb.Artifact(
            name=f"kaggle-checkpoints-{wandb.run.id}",
            type="model",
            metadata={
                "global_step": state.global_step,
                "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                "source_run": wandb.run.id,
                "world_size": world_size,
            },
        )

        # Upload the entire checkpoint, not just model weights.
        artifact.add_dir(str(checkpoint))

        print(
            f"\nUploading {checkpoint.name} to W&B...",
            flush=True,
        )

        uploaded = wandb.run.log_artifact(
            artifact,
            aliases=[
                "latest",
                f"step-{state.global_step}",
            ],
        )

        # Do not continue training until the upload completes.
        uploaded.wait()

        print(
            f"Checkpoint upload completed: {uploaded.name}",
            flush=True,
        )