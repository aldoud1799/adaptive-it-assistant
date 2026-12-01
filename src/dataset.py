from datasets import load_dataset


def load_train_dataset(dataset_name, split="train"):
    return load_dataset(
        dataset_name,
        split=split,

    )


def load_test_dataset(dataset_name, split="test"):
    return load_dataset(
        dataset_name,
        split=split,

    )


def load_val_dataset(dataset_name, split="validation"):
    return load_dataset(
        dataset_name,
        split=split,

    )


def normalize_example(example):
    return {
        "prompt": [
            {
                "role": "user",
                "content": (
                    "Simplify the following text while preserving its meaning:\n\n"
                    + example["source"]
                ),
            }
        ],
        "completion": [
            {
                "role": "assistant",
                "content": example["target"],
            }
        ],
    }

def prepare_dataset(dataset):
    return dataset.map(
        normalize_example,
        remove_columns=dataset.column_names,
        desc="Normalizing dataset",
    )