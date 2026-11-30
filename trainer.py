from trl import SFTTrainer,SFTConfig
import torch
from collections import Counter

def create_training_args(
        output_dir,
        max_length,
        num_train_epochs,
        max_steps,
        train_batch_size,
        eval_batch_size,
        learning_rate,
        gradient_accumulation_steps,
        weight_decay,
        eval_steps,
        eval_strategy,
        report_to,
        logging_steps,
        assistant_only_loss,
        save_strategy,
        save_steps,
        save_total_limit,
        lr_scheduler_type,
        warmup_steps,
):
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        max_length=max_length,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        report_to=report_to,
        logging_steps=logging_steps,
        assistant_only_loss=assistant_only_loss,
        gradient_accumulation_steps=gradient_accumulation_steps,
        use_cpu=False,
        bf16=False,
        fp16=True,
        save_strategy=save_strategy,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        lr_scheduler_type=lr_scheduler_type,
        warmup_steps=warmup_steps,
        completion_only_loss=True,
    )
    return training_args

def create_trainer(
        model,
        args,
        train_dataset,
        eval_dataset,
        processing_class,
        peft_config,
):
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
    )

    def count_trainable_dtypes():
        return Counter(
            str(parameter.dtype)
            for parameter in trainer.model.parameters()
            if parameter.requires_grad
        )

    print("Trainable dtypes before:", count_trainable_dtypes())

    # Keep trainable LoRA weights in FP32 for FP16 gradient scaling.
    # Frozen quantized weights are left untouched.
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(dtype=torch.float32)

    print("Trainable dtypes after:", count_trainable_dtypes())
    print("Trainer precision: fp16 =", args.fp16, "| bf16 =", args.bf16)

    return trainer