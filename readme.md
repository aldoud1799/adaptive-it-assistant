Save the following as **`EXPERIMENT_REPORT.md`** in your repository. It includes the training history, recovery, evaluation results, and limitations without claiming improvements the evidence does not support.

```markdown
# QLoRA Text Simplification on WikiLarge

This repository contains a reusable SFT/LoRA/QLoRA fine-tuning pipeline.

The first completed experiment is a text-simplification adapter for Qwen2.5-1.5B-Instruct trained on WikiLarge.

Author: Abdallah Abbas Eldoud Hamad

Project Type:
Post-training / QLoRA adaptation

Status:
Completed

Date:
2026-12-01

## Summary

This project fine-tuned Qwen/Qwen2.5-1.5B-Instruct for text simplification using QLoRA and eilamc14/wikilarge-clean.

Training completed at optimizer step 15,484. The project demonstrated distributed training, checkpoint backups, and successful recovery into a fresh Kaggle session.

Validation loss improved throughout the recorded evaluation series. However, the final adapter did not demonstrate better test-set SARI than the base model:

- Base SARI: 33.81
- Adapter SARI: 33.72
- Adapter-minus-base difference: −0.10 points
- Paired bootstrap 95% confidence interval: [−2.84, +2.47]

A small blinded, assistant-led qualitative review also identified meaning-preservation problems, including unsupported additions and important omissions.

**Conclusion:** the training and recovery workflow succeeded operationally, but improved text-simplification quality was not established.

---

## Key Takeaways

- Successfully trained a QLoRA adapter for text simplification.
- Successfully implemented checkpoint recovery across Kaggle sessions.
- Successfully validated distributed backup workflow.
- Validation loss improved consistently.
- No test-set SARI improvement was demonstrated.
- Qualitative evaluation revealed multiple meaning-preservation failures.
- The experiment highlights why model evaluation must extend beyond loss metrics.

## 1. Objective

Adapt an instruction-tuned language model to simplify text while preserving its meaning.

Successful simplification should:

1. Preserve important information and relationships.
2. Avoid unsupported additions and changed facts.
3. Reduce unnecessary linguistic complexity.
4. Remain fluent and grammatical.

Lower training or validation loss alone does not establish these outcomes.

---

## 2. Project references

| Item | Value |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Dataset | eilamc14/wikilarge-clean |
| Repository | https://github.com/aldoud1799/sft-pipeline-clean |
| W&B entity | abdullah-abbas-ilxonwat |
| W&B project | phase-3-post-training |
| W&B run ID | h13lg9ka |
| Training dates | November 30–December 1, 2026 |
| Final checkpoint step | 15,484 |
| Evaluation examples | 121 |

### Links

- Training run: https://forge.coreweave.com/wandb/abdullah-abbas-ilxonwat/phase-3-post-training/runs/h13lg9ka
- Final checkpoint: https://forge.coreweave.com/wandb/abdullah-abbas-ilxonwat/phase-3-post-training/artifacts/model/kaggle-checkpoints-h13lg9ka/v26

---

## 3. Training configuration

| Setting | Value |
|---|---|
| Method | QLoRA supervised fine-tuning |
| Quantization | NF4, 4-bit |
| Double quantization | Enabled |
| Quantized compute dtype | FP16 |
| Trainer mixed precision | FP16; BF16 disabled |
| Trainable adapter parameter dtype | FP32 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.0002 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Trainable parameters | 2,179,072 |
| Trainable share of model | Approximately 0.141% |
| Maximum training sequence length | 512 |
| Configured epochs | 2 |
| MAX_STEPS | −1 |
| Per-GPU training batch size | 1 |
| Gradient accumulation | 8 |
| Peak learning rate | 0.0002 |
| Scheduler | Cosine |
| Warmup steps | 929 |
| Weight decay | 0.0005 |
| Completion-only loss | Enabled |
| Assistant-only loss | Disabled |
| Evaluation interval | 1,000 optimizer steps |
| Save/backup interval | 500 optimizer steps |
| Local checkpoint retention | Latest 2 |
| Metric reporting | W&B |

### Dataset representation

Raw `source` and `target` columns were converted into conversational prompt/completion examples.

User prompt:

> Simplify the following text while preserving its meaning:
>
> [source]

Assistant completion:

> [target]

### Important experimental caveat

Training did not use an unchanged configuration throughout:

- Initially: one GPU, effective batch size 8.
- From the step-3,000 resume: two GPUs, effective batch size 16.
- Gradient accumulation remained 8.

This affects data-skipping position, epoch interpretation, and scheduler comparisons.

The experiment must not be described as an unchanged, controlled two-epoch run. The final step count is confirmed, but it does not establish two identical passes through the dataset under one configuration.

---

## 4. Execution environment

Training used Kaggle NVIDIA T4 GPUs, with one Accelerate process per GPU during the two-GPU stage.

### Main package versions recorded and matched during recovery

| Package | Version |
|---|---|
| torch | 2.11.0+cu130 |
| transformers | 5.20.2 |
| trl | 0.29.1 |
| peft | 0.21.2 |
| accelerate | 1.15.0 |
| bitsandbytes | 0.50.2 |
| datasets | 3.6.0 |
| wandb | 0.28.1 |

Matching these packages did not establish that every transitive dependency or hardware behavior was identical.

### Evaluation additions

| Package | Version |
|---|---|
| evaluate | 0.4.6 |
| sacrebleu | 2.6.0 |
| sacremoses | 0.2.0 |

### Kaggle paths

Repository:

`/kaggle/working/sft-pipeline-clean`

Training output:

`/kaggle/working/qwen/checkpoints/simplification-full-01`

Final local checkpoint:

`/kaggle/working/qwen/checkpoints/simplification-full-01/checkpoint-15484`

Kaggle working-directory files are not durable backups.

---

## 5. Distributed training and recovery engineering

### Model placement

Each process selected its local GPU using `LOCAL_RANK`.

The quantized model used:

`device_map={"": local_rank}`

Using `device_map="auto"` had previously caused distributed-training failures.

### Other distributed settings

- Non-reentrant gradient checkpointing.
- `ddp_find_unused_parameters=False`.
- Only the main process initialized and finished W&B.
- Both processes constructed Trainer and called `trainer.train()`.
- Both processes registered the checkpoint callback.
- Training required a local checkpoint instead of silently starting fresh.

### Backup coordination

The checkpoint callback:

1. Ran on checkpoint saves at multiples of 500.
2. Synchronized distributed ranks.
3. Validated checkpoint files on rank zero.
4. Uploaded the entire checkpoint directory.
5. Waited for upload completion.
6. Broadcast upload failures so ranks could stop consistently.

Built-in model uploads were disabled using `WANDB_LOG_MODEL=false`; metric reporting remained enabled.

### Operational issues resolved

- Missing imports in earlier code.
- Stale Kaggle code despite an expected repository update.
- A single-GPU RNG filename assumption that broke the callback after switching to two GPUs.
- Inherited W&B service variables causing run-ID-in-use conflicts.

Launching in an isolated child process without `WANDB_SERVICE` and `_WANDB_SERVICE` resolved the logging conflict.

Unrelated package warnings were not treated as reasons to restart the Kaggle session.

---

## 6. Checkpoint and session timeline

| Milestone | Artifact | Notes |
|---|---|---|
| Step 2,500 | v0 | Single-GPU manual backup |
| Step 3,000 | v1 | Single-GPU automatic backup |
| Step 3,500 | v2 | Two-GPU manual recovery backup |
| Step 4,000 | v3 | Successful automatic two-GPU backup |
| Step 8,500 | v12 | Restored in a fresh Kaggle session |
| Step 13,500 | v22 | Verified committed during training review |
| Step 15,000 | v25 | Last periodic backup |
| Step 15,484 | v26 | Manual final backup |

The step-8,500 checkpoint was downloaded into a fresh Kaggle session. Its recovery files were checked before launch, and training subsequently advanced and produced further backups.

This provides practical evidence that fresh-session recovery worked. It does not establish bit-for-bit identical continuation.

### Final backup

Restore reference:

`abdullah-abbas-ilxonwat/phase-3-post-training/kaggle-checkpoints-h13lg9ka:v26`

Verified properties:

- State: COMMITTED
- Global step: 15,484
- World size: 2
- Aliases: `latest`, `final`, `step-15484`
- File count: 13

Contents:

- README.md
- adapter_config.json
- adapter_model.safetensors
- chat_template.jinja
- optimizer.pt
- rng_state_0.pth
- rng_state_1.pth
- scaler.pt
- scheduler.pt
- tokenizer.json
- tokenizer_config.json
- trainer_state.json
- training_args.bin

The final local Trainer state recorded both `global_step=15484` and `max_steps=15484`.

A separate backup was necessary because 15,484 is not divisible by 500 and the periodic callback skipped it.

The W&B run was independently verified as finished after the final upload.

---

## 7. Training results

### Recorded validation-loss trajectory

| Step | Validation loss |
|---:|---:|
| 3,000 | 0.999266 |
| 4,000 | 0.949570 |
| 5,000 | 0.943633 |
| 6,000 | 0.933022 |
| 7,000 | 0.927757 |
| 8,000 | 0.926618 |
| 9,000 | 0.922800 |
| 10,000 | 0.921001 |
| 11,000 | 0.918326 |
| 12,000 | 0.917778 |
| 13,000 | 0.916181 |
| 14,000 | 0.915675 |
| 15,000 | 0.915171 |

Every evaluation in this recorded step-indexed series improved.

The reduction from step 3,000 to step 15,000 was approximately 8.4%. This is not an improvement relative to an untrained-model validation baseline.

Gains became smaller late in training.

### Last periodic training metrics

At step 15,480:

- Training loss: 0.82445
- Gradient norm: 0.72785
- Learning rate: approximately 5.82e-11

Logging occurred every 10 steps, explaining why the last periodic metrics preceded the confirmed final step of 15,484.

A later server read showed summary `eval/loss` of approximately 0.915204. Its step was not independently resolved in the recorded review, so this report does not assign it to the final checkpoint. The table above is the explicitly mapped evaluation history.

### Stability observations

- One historical gradient norm was logged as `Infinity` at step 8,190.
- Its cause was not established.
- Training continued and subsequent validation results improved.
- Across 698 logged points per metric after fresh-session recovery, no nonfinite training losses or gradient norms were found.

Trainer loss logging may filter NaN/Inf values, so finite logged losses are not proof that every internal computation was finite.

---

## 8. Final evaluation protocol

### Systems

1. **Copy input:** return the source unchanged.
2. **Base:** the Qwen2.5-1.5B-Instruct backbone with the adapter disabled.
3. **Adapter:** the same backbone with the final adapter enabled.

### Fairness controls

The base and adapter used:

- The same loaded 4-bit backbone.
- The same checkpoint tokenizer and chat template.
- The same prompt.
- Greedy decoding.
- One beam.
- A maximum of 256 new tokens.
- No reference text in the model input.

The evaluation compared quantized inference for both systems. It was not a comparison against a full-precision base model.

The generation prompt matched the training instruction.

### Provenance

The script recorded:

- Resolved model and dataset revisions.
- Adapter and tokenizer hashes.
- Evaluation script hash.
- SARI implementation source hash.
- Package versions.
- GPU information.
- Decoding settings and seed.
- Dataset audit information.

The original training backbone commit was not independently pinned, which limits exact backbone-provenance claims.

### Test-set audit

| Check | Result |
|---|---:|
| Test rows | 121 |
| Invalid rows excluded | 0 |
| Exact normalized training-source overlaps excluded | 0 |
| Eligible rows | 121 |
| Evaluated rows | 121 |
| Duplicate normalized test sources | 0 |
| Complete eligible test split | Yes |

Test fingerprint:

`a52e7fc892749293`

The overlap audit used casefolded, whitespace-normalized exact source matching. It did not detect paraphrase leakage, base-model pretraining contamination, or overlap with every other possible data source.

These results describe this dataset revision and protocol, not necessarily the standard WikiLarge benchmark used in published papers.

---

## 9. Full test-set results

SARI, BLEU, and chrF are reported on a 0–100 scale.

| System | SARI ↑ | BLEU ↑ | chrF ↑ | Copy rate | Mean word ratio |
|---|---:|---:|---:|---:|---:|
| Copy input | 57.71 | 46.57 | 78.39 | 100.0% | 1.00 |
| Base | 33.81 | 16.39 | 51.71 | 0.0% | 0.85 |
| Adapter | 33.72 | 26.23 | 48.51 | 1.7% | 0.77 |

Copy rate is descriptive; lower is not always better.

Word ratio is the mean per-example output/source whitespace-word-count ratio. It is not a direct measure of simplicity or factual quality.

### Paired SARI comparison

Adapter minus base:

**−0.10 points**

Paired bootstrap 95% confidence interval:

**[−2.84, +2.47]**

The calculation used 2,000 paired resamples over test rows.

The difference was calculated before display rounding, so it can differ slightly from subtracting the displayed system scores.

### Interpretation

- No SARI improvement was demonstrated.
- The interval does not establish equivalence between systems.
- The adapter improved BLEU but decreased chrF.
- The adapter produced relatively shorter outputs.
- Neither system produced empty outputs.
- Neither system hit the generation limit on these examples.

The bootstrap interval reflects row resampling conditional on this evaluation setup. It does not capture training-seed variability, dataset bias, or all sources of uncertainty.

---

## 10. Metric and reference diagnostics

### Strong copy baseline

The copy-input baseline exceeded both models on SARI.

Reference inspection found:

- No references were identical to their sources under whitespace/case normalization.
- Mean reference/source word-count ratio: 0.777.
- Mean diagnostic token-sequence similarity: 0.733.

Some references required only minor deletions or punctuation changes.

### SARI implementation behavior

The inspected Hugging Face implementation explicitly defines some empty-denominator cases as 1.

In particular:

- If no deletion is attempted, deletion precision remains 1.
- Empty addition cases can also receive full credit.
- Copying can retain substantial keeping credit when source and reference overlap heavily.

A controlled check produced:

| Prediction | SARI |
|---|---:|
| Source copied unchanged | 56.4286 |
| Exact reference | 100.0000 |
| Unrelated sentence | 34.5833 |

These observations help explain the copy baseline but do not invalidate the metric or prove copying is an effective simplification strategy.

The same implementation scored every system. It was not changed after seeing the results.

### Detokenization warning

SacreBLEU warned about tokenized punctuation such as spaces before periods.

The original results were preserved unchanged. A consistently specified detokenization sensitivity analysis remained outstanding at report time.

The warning does not establish that formatting explains the model ranking or the SARI gap.

---

## 11. Blinded qualitative diagnostic

Ten examples were selected using a fixed random seed. Output identities were randomly assigned to A/B and hidden during assessment.

The assessment prioritized:

1. Meaning preservation.
2. Unsupported additions or changed facts.
3. Simplicity.
4. Fluency.

This was an assistant-led diagnostic, not an independent human evaluation.

### Outcomes

| Review example | Test index | Preference |
|---:|---:|---|
| 1 | 18 | Base |
| 2 | 115 | Adapter, narrowly |
| 3 | 31 | Base, with reservations |
| 4 | 19 | Adapter, narrowly |
| 5 | 29 | Neither |
| 6 | 24 | Base |
| 7 | 21 | Base |
| 8 | 8 | Adapter |
| 9 | 114 | Base, narrowly |
| 10 | 118 | Base |

Totals:

- Base preferred: 6
- Adapter preferred: 3
- Neither acceptable: 1

Several preferences were relative wins between imperfect outputs, not judgments of full correctness.

### Unsupported adapter additions

Examples included:

- Replacing a byte-unit explanation with a claim about “megabyte” originating in 1965.
- Adding a 2004 start date to an MMA-league description.
- Replacing a town-charter event with a claim about a municipality in Belgium.

The byte-unit source itself appeared malformed, complicating that example. The other cases independently demonstrated unsupported substitution.

### Information loss

Adapter outputs sometimes removed:

- The organization performing an action.
- A stated reason for an action.
- The identity and type of an entity.

### Base-model limitations

The base model also made errors, including:

- Turning “private” into “privately funded.”
- Omitting information.
- Making awkward rewrites.
- Failing to resolve a malformed source faithfully.

### Scope limitation

Ten examples are insufficient for a reliable error-rate estimate.

Some displayed review examples had already appeared during earlier diagnostics, so blinding was not perfect. The assessment should not be represented as a fully independent blinded human study.

---

## 12. Why lower loss did not establish better simplification

Training loss measures fit to target sequences under the training objective.

It does not directly guarantee:

- Preserved facts.
- Preserved relationships.
- Appropriate simplification.
- Robustness to unfamiliar inputs.

The experiment demonstrated that improving validation loss can coexist with unchanged test SARI and qualitative meaning errors.

Possible explanations worth investigating include dataset characteristics, objective/task mismatch, training choices, and decoding behavior.

These remain hypotheses. The experiment did not isolate their causal contributions.

---

## 13. Supported and unsupported claims

### Supported

- A QLoRA adapter was trained to the confirmed final step.
- Two-GPU training and remote checkpoint backups were implemented.
- A fresh Kaggle session successfully resumed from a saved checkpoint.
- Validation loss improved across the mapped evaluation series.
- A reproducible comparison was completed on all 121 eligible test examples.
- The adapter did not demonstrate a SARI improvement over the base.
- Qualitative review identified unsupported additions and omissions.

### Not supported

- The adapter is better than the base model overall.
- The adapter reliably preserves meaning.
- Shorter output proves better simplification.
- Improved BLEU proves improved factuality.
- The results establish state-of-the-art performance.
- The run was an unchanged, controlled two-epoch experiment.
- The two-GPU stage achieved a measured speedup over one GPU.
- The qualitative review was an independent human study.

---

## 14. Recommended publication wording

> Fine-tuned Qwen2.5-1.5B-Instruct for text simplification using QLoRA, with distributed checkpoint backups and fresh-session recovery. Validation loss improved, but evaluation on 121 held-out examples did not demonstrate a SARI improvement over the base model: 33.72 versus 33.81, with a paired difference of −0.10 points and a bootstrap 95% interval of [−2.84, +2.47]. A small assistant-led qualitative review identified unsupported additions and information loss, highlighting the limits of loss-based model selection.

This project can demonstrate engineering rigor and honest evaluation even without a positive model-quality result.

---

## 15. Remaining work

### Preserve evidence

Back up the evaluation outputs, script, and review records:

- predictions.jsonl
- metrics.json
- metadata.json
- report.md
- Evaluation script and dependency versions
- Review selection, A/B mapping, and judgments
- This experiment report

At report time, the final model checkpoint was remotely committed, but a remote backup of the evaluation directory had not been confirmed.

### Evaluation improvements

1. Specify and test consistent detokenization.
2. Validate scoring conventions against an established toolkit if pursuing literature comparisons.
3. Perform a structured human review with independent raters where feasible.
4. Consider complementary semantic metrics without treating them as factuality guarantees.
5. Expand evaluation beyond this small test split.
6. Check dataset and model licenses before redistributing examples or weights.

### Future experiments

Any subsequent prompt or training tuning should use development data.

The 121-example test set has now been inspected and should not be treated as untouched evidence for future iterative model selection. A new untouched final assessment set is needed for stronger claims about subsequent improvements.

Do not select a new metric or scoring convention solely because it produces a favorable ranking.

---

## 16. Local evaluation outputs

Full evaluation directory:

`/kaggle/working/qwen/evaluations/full-test-20261201-190657-542438`

Artifacts produced:

| File | Purpose |
|---|---|
| predictions.jsonl | Inputs, references, model outputs, per-example SARI |
| metrics.json | Aggregate metrics and paired bootstrap interval |
| metadata.json | Revisions, hashes, versions, settings, audit |
| report.md | Automatically generated results summary |

The results in this document were compiled from W&B checks and Kaggle outputs reviewed during the experiment. This document does not replace the machine-readable records.

---

## Final conclusion

**Operational outcome: successful.**

Training completed, backups were verified, and fresh-session recovery worked.

**Model-quality outcome: improvement not demonstrated.**

The adapter reduced validation loss but did not improve test SARI over the base model. Qualitative diagnostics exposed meaning-preservation failures.

The principal value of this experiment is a reproducible post-training workflow and a documented example of why generative-model evaluation must extend beyond training loss.

## Engineering Skills Demonstrated

- QLoRA fine-tuning
- Hugging Face TRL
- PEFT
- W&B experiment tracking
- Distributed checkpointing
- Multi-session recovery
- Multi-GPU training
- Evaluation pipeline design
- Statistical evaluation
- Bootstrap confidence intervals
- Reproducible experimentation

## AI Assistance Disclosure

This report was written with the assistance of AI tools.

AI was used to:
- Improve grammar and wording.
- Improve report structure and readability.
- Help summarize experiment outputs.

All experimental design decisions, model training, checkpoint recovery,
evaluation execution, metric collection, result interpretation, and
final conclusions were reviewed and verified by the author.

The reported results reflect the actual experimental outcomes.
```
