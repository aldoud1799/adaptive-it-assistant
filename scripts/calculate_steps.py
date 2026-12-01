from src.dataset import load_train_dataset
from src.config import (
    TRAIN_BATCH_SIZE,
    ACCUM_STEPS,
    DATASET_NAME,
)


train_dataset = load_train_dataset(DATASET_NAME)

effective_batch_size = TRAIN_BATCH_SIZE * ACCUM_STEPS

steps_per_epoch = (
    len(train_dataset) + effective_batch_size - 1
) // effective_batch_size

print("Dataset columns:", train_dataset.column_names)
print("Training examples:", len(train_dataset))
print("Effective batch size:", effective_batch_size)
print("Optimizer steps per epoch:", steps_per_epoch)