from src.config import (EVAL_STEPS,EVAL_STRATEGY,WEIGHT_DECAY,EVAL_BATCH_SIZE,MAX_LENGTH,MAX_STEPS,OUTPUT_DIR,DATASET_NAME,MODEL_NAME,NUM_TRAIN_EPOCHS,
                    WARMUP_STEPS,DROPOUT,TRAIN_BATCH_SIZE,LEARNING_RATE,ACCUM_STEPS,BIAS,LORA_ALPHA,LORA_DROPOUT,R,TARGET_MODULES,TASKTYPE,SAVE_STEPS,SAVE_STRATEGY,SAVE_TOTAL_LIMIT,
                    LOGGING_STEPS,ASSISTANT_ONLY_LOSS,LOAD_IN_4BIT,BNB_4BIT_QUANT_TYPE,BNB_4BIT_COMPUTE_DTYPE,BNB_4BIT_USE_DOUBLE_QUANT,LR_SCHEDULER_TYPE,WARMUP_RATIO)
from src.dataset import load_train_dataset,load_test_dataset,load_val_dataset,prepare_dataset,normalize_example
from src.model import load_tokenizer,load_model,load_tokenizer,create_quantization_config
from src.peft_config import create_lora_config
from src.trainer import create_trainer,create_training_args
from transformers.trainer_utils import get_last_checkpoint
import os
import torch
import wandb
from scripts.checkpoint_backup import WandbCheckpointBackup
from src.config import WANDB_ENTITY, WANDB_PROJECT, WANDB_RUN_NAME
from accelerate import PartialState
def initialize_wandb():
    # Use an existing environment credential when available.
    api_key = os.environ.get("WANDB_API_KEY")

    # On Kaggle, read the secret named "W&B".
    if not api_key:
        from kaggle_secrets import UserSecretsClient

        api_key = UserSecretsClient().get_secret("W&B")

    # Override the disabled mode used during the smoke test.
    os.environ["WANDB_MODE"] = "online"

    wandb.login(key=api_key)
    os.environ["WANDB_MODE"] = "online"
    os.environ["WANDB_LOG_MODEL"] = "false"
    wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        job_type="training",
        id="h13lg9ka",
        resume="must",
    )



def main():
    distributed = PartialState()

    if distributed.num_processes != 2:
        raise RuntimeError(
            "This launch expects two processes. "
            "Use the Accelerate command shown below."
        )

    # Apply on both processes before Trainer is constructed.
    os.environ["WANDB_LOG_MODEL"] = "false"

    # Only rank zero logs in and initializes the W&B run.
    if distributed.is_main_process:
        initialize_wandb()

    distributed.wait_for_everyone()

    print(
        f"Rank {distributed.process_index}: "
        f"device={distributed.device}",
        flush=True,
    )
    #===============================================================================
    # FRESH START OVERRIDE FLAG
    #===============================================================================
    FRESH_START = False
    #===============================================================================
    #LOAD THE TOKENIZER AND THE MODEL
    #===============================================================================
    tokenizer = load_tokenizer(
        MODEL_NAME
    )

    quantization_config = create_quantization_config(
        load_in_4bit=LOAD_IN_4BIT,
        quant_type=BNB_4BIT_QUANT_TYPE,
        compute_dtype=BNB_4BIT_COMPUTE_DTYPE,
        use_double_quant=BNB_4BIT_USE_DOUBLE_QUANT,
    )

    model = load_model(
        model_name=MODEL_NAME,
        quantization_config=quantization_config,
    )

    model.config.pad_token_id = (
        tokenizer.pad_token_id
    )
    #===============================================================================
    #LOAD THE DATASET
    #===============================================================================
    with distributed.main_process_first():
        train_dataset = load_train_dataset(DATASET_NAME)
        val_dataset = load_val_dataset(DATASET_NAME)

        train_dataset = prepare_dataset(train_dataset)
        val_dataset = prepare_dataset(val_dataset)
    #===============================================================================
    #CREATE SFT CONFIG AND SFT TRAINER
    #===============================================================================
    training_args = create_training_args(
        output_dir=OUTPUT_DIR,
        max_length=MAX_LENGTH,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        max_steps=MAX_STEPS,
        train_batch_size=TRAIN_BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        gradient_accumulation_steps=ACCUM_STEPS,
        weight_decay=WEIGHT_DECAY,
        eval_steps=EVAL_STEPS,
        eval_strategy=EVAL_STRATEGY,
        report_to="wandb",
        logging_steps=LOGGING_STEPS,
        assistant_only_loss=ASSISTANT_ONLY_LOSS,
        save_strategy=SAVE_STRATEGY,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        warmup_steps=WARMUP_STEPS,

    )
    training_args.ddp_find_unused_parameters = False

    training_args.gradient_checkpointing_kwargs = {
        "use_reentrant": False,
    }
    lora_config = create_lora_config(
        r=R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias=BIAS,
        task_type=TASKTYPE
    )

    trainer = create_trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        peft_config=lora_config
    )
    #===============================================================================
    #START TRAINING
    #===============================================================================
    trainer.add_callback(
        WandbCheckpointBackup(every_steps=500)
    )
    trainer.model.print_trainable_parameters()

    print(
        "Model memory footprint:",
        round(
            trainer.model.get_memory_footprint()
            / 1024 ** 3,
            2,
        ),
        "GB",
    )
    latest_checkpoint =(None if FRESH_START else get_last_checkpoint(OUTPUT_DIR))

    # Continue from the latest local checkpoint.
    # For this recovery, do not silently start from scratch.
    latest_checkpoint = get_last_checkpoint(OUTPUT_DIR)

    if latest_checkpoint is None:
        raise RuntimeError(
            f"No checkpoint found in {OUTPUT_DIR}. "
            "Restore the W&B backup before training."
        )

    if distributed.is_main_process:
        print(
            f"Resuming from checkpoint: {latest_checkpoint}",
            flush=True,
        )

    training_result = trainer.train(
        resume_from_checkpoint=latest_checkpoint
    )

    print("TRAINING IS COMPLETE")
    print(training_result.metrics)
    #===============================================================================
    #SAVE THE MODEL AND THE TOKENIZER
    #===============================================================================
    # Trainer handles whether this process should write model files.
    trainer.save_model(OUTPUT_DIR)

    if distributed.is_main_process:
        tokenizer.save_pretrained(OUTPUT_DIR)

        print("TRAINING IS COMPLETE")
        print(training_result.metrics)
        print(f"Final model saved to {OUTPUT_DIR}")

    distributed.wait_for_everyone()

    if distributed.is_main_process:
        wandb.finish()

if __name__ == "__main__":
    main()