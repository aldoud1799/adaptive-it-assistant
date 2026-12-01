from pathlib import Path

import torch

from src.config import (
    DATASET_NAME,
    TRAIN_BATCH_SIZE,
    ACCUM_STEPS,
    OUTPUT_DIR,
)

from src.dataset import (
    load_train_dataset,
    prepare_dataset,
)


def main():
    print("=" * 60)
    print("SFT PIPELINE PREFLIGHT CHECK")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Check CUDA and GPU
    # ---------------------------------------------------------
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. In Colab, select:\n"
            "Runtime -> Change runtime type -> T4 GPU"
        )

    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory_gb = (
        torch.cuda.get_device_properties(0).total_memory / 1024**3
    )

    print(f"[OK] CUDA available: {torch.cuda.is_available()}")
    print(f"[OK] GPU: {gpu_name}")
    print(f"[OK] GPU memory: {gpu_memory_gb:.2f} GB")

    # ---------------------------------------------------------
    # 2. Check configuration
    # ---------------------------------------------------------
    if TRAIN_BATCH_SIZE <= 0:
        raise ValueError("TRAIN_BATCH_SIZE must be greater than zero.")

    if ACCUM_STEPS <= 0:
        raise ValueError("ACCUM_STEPS must be greater than zero.")

    # This experiment uses one training process per GPU.
    num_processes = 2
    effective_batch_size = TRAIN_BATCH_SIZE * ACCUM_STEPS * num_processes

    print(f"[OK] Dataset name: {DATASET_NAME}")
    print(f"[OK] Per-device batch size: {TRAIN_BATCH_SIZE}")
    print(f"[OK] Gradient accumulation steps: {ACCUM_STEPS}")
    print(f"[OK] Effective batch size: {effective_batch_size}")

    # ---------------------------------------------------------
    # 3. Check output directory
    # ---------------------------------------------------------
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    test_file = output_path / ".write_test"

    try:
        test_file.write_text("write test", encoding="utf-8")
        test_file.unlink()
    except OSError as error:
        raise RuntimeError(
            f"Cannot write to OUTPUT_DIR: {output_path}"
        ) from error

    print(f"[OK] Output directory exists: {output_path}")
    print("[OK] Output directory is writable")

    output_string = str(output_path)

    if "/content/drive/" in output_string:
        print("[OK] Output directory appears to be on Google Drive")
    else:
        print(
            "[WARNING] OUTPUT_DIR does not appear to be on Google Drive.\n"
            "          Colab may delete checkpoints when the session ends."
        )

    # ---------------------------------------------------------
    # 4. Load raw training dataset
    # ---------------------------------------------------------
    print("\nLoading raw training dataset...")

    raw_train_dataset = load_train_dataset(DATASET_NAME)

    if len(raw_train_dataset) == 0:
        raise RuntimeError("The training dataset is empty.")

    expected_raw_columns = {"source", "target"}
    actual_raw_columns = set(raw_train_dataset.column_names)

    missing_columns = expected_raw_columns - actual_raw_columns

    if missing_columns:
        raise RuntimeError(
            "The raw dataset is missing required columns: "
            f"{sorted(missing_columns)}. "
            f"Available columns: {raw_train_dataset.column_names}"
        )

    print(f"[OK] Training examples: {len(raw_train_dataset):,}")
    print(f"[OK] Raw columns: {raw_train_dataset.column_names}")

    # ---------------------------------------------------------
    # 5. Prepare a small sample instead of mapping all 123k rows
    # ---------------------------------------------------------
    sample_size = min(3, len(raw_train_dataset))
    raw_sample = raw_train_dataset.select(range(sample_size))
    prepared_sample = prepare_dataset(raw_sample)

    # Check the prompt/completion format used by training.
    expected_columns = {"prompt", "completion"}

    if set(prepared_sample.column_names) != expected_columns:
        raise RuntimeError(
            f"Expected prompt/completion columns, "
            f"got: {prepared_sample.column_names}"
        )

    first_example = prepared_sample[0]
    prompt = first_example["prompt"]
    completion = first_example["completion"]

    if len(prompt) != 1 or len(completion) != 1:
        raise RuntimeError("Expected one prompt and one completion message.")

    if prompt[0]["role"] != "user":
        raise RuntimeError("The prompt must have role='user'.")

    if completion[0]["role"] != "assistant":
        raise RuntimeError("The completion must have role='assistant'.")

    if not prompt[0]["content"].strip():
        raise RuntimeError("The prompt is empty.")

    if not completion[0]["content"].strip():
        raise RuntimeError("The completion is empty.")

    print("[OK] Prepared columns: prompt, completion")
    print("[OK] Message roles: user -> assistant")

    print("\nPrepared example:")
    print("-" * 60)
    print(first_example)
    print("-" * 60)

    # ---------------------------------------------------------
    # 6. Calculate optimizer steps
    # ---------------------------------------------------------
    steps_per_epoch = (
        len(raw_train_dataset) + effective_batch_size - 1
    ) // effective_batch_size

    two_epoch_steps = steps_per_epoch * 2

    print(f"[OK] Approximate optimizer steps per epoch: {steps_per_epoch:,}")
    print(f"[OK] Estimated steps for two epochs: {two_epoch_steps:,}")

    print("\n" + "=" * 60)
    print("PREFLIGHT PASSED")
    print("Dataset and configuration checks passed.")
    print("Checkpoint and distributed-launch checks are still required.")
    print("This check did not start training.")
    print("=" * 60)


if __name__ == "__main__":
    main()