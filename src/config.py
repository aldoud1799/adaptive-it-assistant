import torch
#===============================================================================
#MODEL NAME
#===============================================================================
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

#===============================================================================
#DATASETS
#===============================================================================
# 1. Text simplification training
DATASET_NAME = "eilamc14/wikilarge-clean"
# 2. BGL log-analysis training
DATASET_NAME_2 = "logfit-project/BGL"
# 3. HDFS log-analysis training
DATASET_NAME_3 = "logfit-project/HDFS_v1"
# 4. Logical reasoning training
DATASET_NAME_4 = "rlhf-and-friends/proofwriter"

#===============================================================================
#OUTPUT DIRECTORY
#===============================================================================
OUTPUT_DIR = "/kaggle/working/qwen/checkpoints/simplification-full-01"

#===============================================================================
#TRAINING
#===============================================================================
MAX_LENGTH = 512
NUM_TRAIN_EPOCHS=2
MAX_STEPS=-1
WARMUP_STEPS = 929

SAVE_STEPS = 500
SAVE_STRATEGY = "steps"
SAVE_TOTAL_LIMIT = 2

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0005
DROPOUT = 2e-4

TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1
ACCUM_STEPS = 8

EVAL_STRATEGY = "steps"
EVAL_STEPS = 1000
LOGGING_STEPS = 10

ASSISTANT_ONLY_LOSS = False


#===============================================================================
#SCHEDULAR
#===============================================================================
LR_SCHEDULER_TYPE = "cosine"
WARMUP_RATIO = 0.03

#===============================================================================
#LORA
#===============================================================================
R=8
LORA_ALPHA = 16
LORA_DROPOUT = DROPOUT
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]
#down_proj
#gate_proj
#up_proj
#lm_head
BIAS = "none"
TASKTYPE="CAUSAL_LM"

#===============================================================================
#QLoRA
#===============================================================================
LOAD_IN_4BIT = True
BNB_4BIT_QUANT_TYPE = "nf4"
BNB_4BIT_COMPUTE_DTYPE = torch.float16
BNB_4BIT_USE_DOUBLE_QUANT = True

#===============================================================================
#W&B
#===============================================================================
WANDB_PROJECT = "phase-3-post-training"
WANDB_RUN_NAME = (
    "qwen2.5-1.5b-instruct-qlora-r8"
)
WANDB_ENTITY = "abdullah-abbas-ilxonwat"