"""Reproducible base-versus-QLoRA text-simplification evaluation.

No training, W&B run creation, or automatic publishing.

Additional evaluation dependencies:
    evaluate
    sacrebleu

First run a small smoke test. Use --limit 0 for the complete eligible
test split. Output directories must be new to avoid overwriting results.
"""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import inspect
import json
from pathlib import Path
import platform
import random
import re

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import PeftModel
from sacrebleu.metrics import BLEU, CHRF
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET = "eilamc14/wikilarge-clean"
TRAINING_RUN = "abdullah-abbas-ilxonwat/phase-3-post-training/h13lg9ka"
ADAPTER_ARTIFACT = (
    "abdullah-abbas-ilxonwat/phase-3-post-training/"
    "kaggle-checkpoints-h13lg9ka:v26"
)
PROMPT_PREFIX = (
    "Simplify the following text while preserving its meaning:\n\n"
)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text):
    # Exact normalized overlap check, not a semantic leakage detector.
    return re.sub(r"\s+", " ", text).strip().casefold()


def package_versions():
    names = [
        "torch", "transformers", "peft", "bitsandbytes",
        "datasets", "evaluate", "sacrebleu", "numpy",
        "accelerate", "huggingface-hub", "tokenizers",
    ]
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter",
        default=(
            "/kaggle/working/qwen/checkpoints/"
            "simplification-full-01/checkpoint-15484"
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--limit", type=int, default=20,
        help="Number of eligible examples; 0 means all. Default is a pilot.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--dataset-revision", default="main")
    return parser.parse_args()


def prepare_examples(dataset_revision, limit, seed):
    train = load_dataset(
        DATASET, split="train", revision=dataset_revision
    )
    test = load_dataset(
        DATASET, split="test", revision=dataset_revision
    )

    for name, split in [("train", train), ("test", test)]:
        if not {"source", "target"}.issubset(split.column_names):
            raise ValueError(f"Unexpected {name} columns: {split.column_names}")

    train_sources = {
        normalize(row["source"])
        for row in train
        if isinstance(row["source"], str)
    }

    eligible = []
    overlap_count = 0
    invalid_count = 0

    for index, row in enumerate(test):
        source, target = row["source"], row["target"]
        if (
            not isinstance(source, str)
            or not isinstance(target, str)
            or not source.strip()
            or not target.strip()
        ):
            invalid_count += 1
            continue

        if normalize(source) in train_sources:
            overlap_count += 1
            continue

        eligible.append({
            "test_index": index,
            "source": source,
            "reference": target,
        })

    # A fixed random subset, never selected by model performance.
    random.Random(seed).shuffle(eligible)
    selected = eligible if limit == 0 else eligible[:limit]

    if not selected:
        raise ValueError("No eligible evaluation examples.")

    audit = {
        "test_rows": len(test),
        "invalid_rows_excluded": invalid_count,
        "train_source_overlap_rows_excluded": overlap_count,
        "eligible_rows": len(eligible),
        "evaluated_rows": len(selected),
        "complete_eligible_test_split": len(selected) == len(eligible),
        "test_fingerprint": test._fingerprint,
        "overlap_rule": "casefolded, whitespace-normalized exact source match",
        "test_duplicate_source_rows": (
            len(selected) - len({normalize(x["source"]) for x in selected})
        ),
    }
    return selected, audit


def main():
    args = parse_args()
    if (
        args.limit < 0
        or args.bootstrap < 100
        or args.max_new_tokens < 1
        or args.max_input_tokens < 1
    ):
        raise ValueError("Invalid evaluation arguments.")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this configuration.")

    adapter_path = Path(args.adapter).resolve()
    required = [
        "adapter_config.json", "adapter_model.safetensors",
        "tokenizer.json", "tokenizer_config.json",
    ]
    for name in required:
        if not (adapter_path / name).is_file():
            raise FileNotFoundError(adapter_path / name)

    adapter_config = json.loads(
        (adapter_path / "adapter_config.json").read_text()
    )
    if adapter_config.get("base_model_name_or_path") != MODEL:
        raise ValueError("Adapter does not identify the expected base model.")
    if adapter_config.get("bias", "none") != "none":
        raise ValueError("Shared-backbone comparison expects bias='none'.")

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Request deterministic implementations where available.
    # CUDA/library differences can still affect reproducibility.
    torch.use_deterministic_algorithms(True, warn_only=True)

    hub = HfApi()
    model_revision = hub.model_info(
        MODEL, revision=args.model_revision
    ).sha
    dataset_revision = hub.dataset_info(
        DATASET, revision=args.dataset_revision
    ).sha

    examples, audit = prepare_examples(
        dataset_revision, args.limit, args.seed
    )

    # evaluate's SARI implementation; record its downloaded source hash.
    sari = evaluate.load("sari")
    sari_source = Path(inspect.getfile(type(sari)))

    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "resolved_model_revision": model_revision,
        "dataset": DATASET,
        "resolved_dataset_revision": dataset_revision,
        "split": "test",
        "training_run": TRAINING_RUN,
        "adapter_artifact_reference": ADAPTER_ARTIFACT,
        "adapter_directory": str(adapter_path),
        "adapter_sha256": sha256_file(
            adapter_path / "adapter_model.safetensors"
        ),
        "adapter_config": adapter_config,
        "tokenizer_sha256": sha256_file(adapter_path / "tokenizer.json"),
        "sari_implementation_sha256": sha256_file(sari_source),
        "script_sha256": sha256_file(__file__),
        "packages": package_versions(),
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "seed": args.seed,
        "prompt_prefix": PROMPT_PREFIX,
        "quantization": "NF4 4-bit, double quantization, FP16 compute",
        "decoding": {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": args.max_new_tokens,
            "max_input_tokens": args.max_input_tokens,
            "input_truncation": False,
        },
        "audit": audit,
        "limitations": [
            "One reference per example; other valid rewrites may score poorly.",
            "Exact source overlap filtering does not detect paraphrase leakage.",
            "Base-model pretraining contamination is unknown.",
            "The original training backbone commit was not independently pinned.",
            "Greedy decoding does not guarantee bit-identical CUDA results.",
            "Training changed from effective batch 8 to 16 at step 3000.",
            "Automatic metrics do not establish factuality or human preference.",
        ],
    }
    write_json(output / "metadata.json", metadata)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.get_vocab().get("<|im_end|>")
    if im_end is not None:
        eos_ids.add(im_end)
    eos_ids.discard(None)
    if not eos_ids:
        raise ValueError("No valid end-of-sequence token found.")

    backbone = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=model_revision,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(
        backbone, str(adapter_path), is_trainable=False
    )
    model.eval()
    model.config.use_cache = True

    bleu = BLEU(tokenize="13a")
    chrf = CHRF()  # Standard chrF, not chrF++.
    rows = []

    with (output / "predictions.jsonl").open("x", encoding="utf-8") as log:
        for number, example in enumerate(examples, start=1):
            row = dict(example)
            messages = [{
                "role": "user",
                "content": PROMPT_PREFIX + row["source"],
            }]
            inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            prompt_tokens = inputs["input_ids"].shape[1]
            if prompt_tokens > args.max_input_tokens:
                raise ValueError(
                    f"Test row {row['test_index']} has {prompt_tokens} "
                    "prompt tokens. No truncation was applied. "
                    "Review the input limit before rerunning."
                )
            inputs = inputs.to("cuda:0")
            row["prompt_tokens"] = prompt_tokens
            row["copy_input"] = row["source"]

            for label in ["base", "adapter"]:
                # Same loaded backbone, with LoRA disabled for the base.
                context = (
                    model.disable_adapter()
                    if label == "base" else nullcontext()
                )
                with context, torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=args.max_new_tokens,
                        eos_token_id=sorted(eos_ids),
                        pad_token_id=tokenizer.pad_token_id,
                        use_cache=True,
                    )

                tokens = generated[0, prompt_tokens:]
                row[label] = tokenizer.decode(
                    tokens, skip_special_tokens=True
                ).strip()
                row[f"{label}_generated_tokens"] = len(tokens)
                row[f"{label}_limit_hit"] = bool(
                    len(tokens) >= args.max_new_tokens
                    and int(tokens[-1]) not in eos_ids
                )

            for label in ["copy_input", "base", "adapter"]:
                row[f"{label}_sari"] = float(sari.compute(
                    sources=[row["source"]],
                    predictions=[row[label]],
                    references=[[row["reference"]]],
                )["sari"])

            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(f"Evaluated {number}/{len(examples)}", flush=True)

    sources = [x["source"] for x in rows]
    references = [x["reference"] for x in rows]
    results = {}

    for label in ["copy_input", "base", "adapter"]:
        predictions = [x[label] for x in rows]
        bleu_result = bleu.corpus_score(predictions, [references])
        chrf_result = chrf.corpus_score(predictions, [references])

        results[label] = {
            "sari": float(np.mean([x[f"{label}_sari"] for x in rows])),
            "bleu": float(bleu_result.score),
            "chrf": float(chrf_result.score),
            "copy_rate_percent": float(100 * np.mean([
                normalize(p) == normalize(s)
                for p, s in zip(predictions, sources)
            ])),
            "mean_word_length_ratio": float(np.mean([
                len(p.split()) / max(1, len(s.split()))
                for p, s in zip(predictions, sources)
            ])),
            "empty_output_rate_percent": float(
                100 * np.mean([not p.strip() for p in predictions])
            ),
        }
        if label != "copy_input":
            results[label]["generation_limit_hit_percent"] = float(
                100 * np.mean([x[f"{label}_limit_hit"] for x in rows])
            )

    differences = np.array([
        x["adapter_sari"] - x["base_sari"] for x in rows
    ])
    rng = np.random.default_rng(args.seed)
    bootstrap = np.array([
        rng.choice(differences, size=len(differences), replace=True).mean()
        for _ in range(args.bootstrap)
    ])
    comparison = {
        "adapter_minus_base_sari": float(differences.mean()),
        "paired_bootstrap_95_percent_ci": [
            float(x) for x in np.quantile(bootstrap, [0.025, 0.975])
        ],
        "bootstrap_resamples": args.bootstrap,
        "bootstrap_unit": "test row; duplicates may violate independence",
    }

    write_json(output / "metrics.json", {
        "n": len(rows),
        "systems": results,
        "comparison": comparison,
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
    })

    report = [
        "# Text simplification evaluation",
        "",
        f"- Examples evaluated: **{len(rows)}**",
        f"- Full eligible test split: **{audit['complete_eligible_test_split']}**",
        f"- Train-source overlaps excluded: **{audit['train_source_overlap_rows_excluded']}**",
        "- Scores are on a 0–100 scale.",
        "",
        "| System | SARI ↑ | BLEU ↑ | chrF ↑ | Copy rate ↓ | Word ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, scores in results.items():
        report.append(
            f"| {label} | {scores['sari']:.2f} | "
            f"{scores['bleu']:.2f} | {scores['chrf']:.2f} | "
            f"{scores['copy_rate_percent']:.1f}% | "
            f"{scores['mean_word_length_ratio']:.2f} |"
        )

    low, high = comparison["paired_bootstrap_95_percent_ci"]
    report += [
        "",
        f"Adapter − base SARI: **{differences.mean():+.2f} points** "
        f"(paired bootstrap 95% CI: **{low:+.2f} to {high:+.2f}**).",
        "",
        "## Interpretation and limitations",
        "",
        "- Pilot subsets are not full-test benchmark results.",
        "- Shorter outputs are not automatically better; word ratio is descriptive.",
        "- BLEU and chrF measure reference overlap, not factual correctness.",
        "- SARI is useful for simplification but does not prove meaning preservation.",
        "- Confidence intervals cover row sampling, not training-seed variability.",
        "- Review generation-limit-hit rates before accepting the decoding budget.",
        "- Compare human ratings of simplicity, meaning, fluency, and hallucinations.",
        "- Record the GPU/batch-size change when describing the training experiment.",
        "- Verify dataset/model licenses and attribution before redistributing examples.",
        "",
        "Use metadata.json and predictions.jsonl alongside this report.",
    ]
    (output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(f"Evaluation completed. Results: {output}")


if __name__ == "__main__":
    main()