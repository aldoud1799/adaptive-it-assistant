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

    effective_batch_size = TRAIN_BATCH_SIZE * ACCUM_STEPS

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

    if prepared_sample.column_names != ["messages"]:
        raise RuntimeError(
            "Prepared dataset must contain only the messages column.\n"
            f"Actual columns: {prepared_sample.column_names}"
        )

    first_example = prepared_sample[0]
    messages = first_example["messages"]

    if len(messages) != 2:
        raise RuntimeError(
            "Each example must contain exactly two messages."
        )

    if messages[0]["role"] != "user":
        raise RuntimeError(
            "The first message must have role='user'."
        )

    if messages[1]["role"] != "assistant":
        raise RuntimeError(
            "The second message must have role='assistant'."
        )

    if not messages[0]["content"].strip():
        raise RuntimeError("The user message content is empty.")

    if not messages[1]["content"].strip():
        raise RuntimeError("The assistant message content is empty.")

    print(f"[OK] Prepared columns: {prepared_sample.column_names}")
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

    print(f"[OK] Optimizer steps per epoch: {steps_per_epoch:,}")
    print(f"[OK] Estimated steps for two epochs: {two_epoch_steps:,}")

    print("\n" + "=" * 60)
    print("PREFLIGHT PASSED")
    print("You can now run: python train.py")
    print("=" * 60)


if __name__ == "__main__":
    main()