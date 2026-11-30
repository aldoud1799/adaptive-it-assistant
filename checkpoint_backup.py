from pathlib import Path

import wandb
from transformers import TrainerCallback


class WandbCheckpointBackup(TrainerCallback):
    def __init__(self, every_steps=2500):
        self.every_steps = every_steps

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control

        if state.global_step % self.every_steps != 0:
            return control

        if wandb.run is None:
            raise RuntimeError(
                "W&B must be initialized before checkpoint backup."
            )

        checkpoint = (
            Path(args.output_dir)
            / f"checkpoint-{state.global_step}"
        )

        # Required for this single-device LoRA training setup.
        required_files = [
            "adapter_config.json",
            "adapter_model.safetensors",
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
        ]

        for name in required_files:
            file = checkpoint / name

            if not file.is_file() or file.stat().st_size == 0:
                raise RuntimeError(
                    f"Checkpoint backup blocked: missing/empty {file}"
                )

        artifact = wandb.Artifact(
            name=f"kaggle-checkpoints-{wandb.run.id}",
            type="model",
            metadata={
                "global_step": state.global_step,
                "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                "source_run": wandb.run.id,
            },
        )

        # Include the whole directory, including tokenizer and scaler.
        artifact.add_dir(str(checkpoint))

        print(f"\nUploading {checkpoint.name} to W&B...")

        uploaded = wandb.run.log_artifact(
            artifact,
            aliases=["latest", f"step-{state.global_step}"],
        )
        uploaded.wait()

        print(f"Checkpoint upload completed: {uploaded.name}")

        return control