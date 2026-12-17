#=====================================================
# MODEL NAME , DATASET AND OUTPUT DIRECTORY
#=====================================================

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"

DATASET_NAME = "trl-lib/Capybara"

OUTPUT_DIR = "/content/drive/MyDrive/SmolLM2-135M"

#=====================================================
# TRAINING ARGS
#=====================================================
MAX_LENGTH = 2048
TRAIN_BATCH =1
EVAL_BATCH =1
MAX_STEPS =-1
GRAD_ACUM =64
NUM_EPOCHES =2
LOGGING_STEPS =10

#REPORT_TO =None

SAVE_STRATEGY ="steps"
SAVE_STEPS = 250
SAVE_TOTAL_LIMIT = 2

EVAL_STRATEGY ="steps"
EVAL_STEPS = 1000

LEARNIG_RATE = 2e-4
WEIGHT_DECAY = 0.0005
DROPOUT = 0.1

BF16 = False
FP16 = True

LR_SCHEDULAR_TYPE = "cosine"
WARMUP_STEPS =929
WARMUP_RATIO = 0.03


GRADIENT_CHECKPOINTING=True,
GRADIENT_CHECKPOINTING_KWARGS={"use_reentrant":False}


#=====================================================
# LORA CONFIG
#=====================================================
R= 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
TARGET_MODULES= ["q_proj","k_proj","v_proj","o_proj",
                 "gate_proj","up_proj","down_proj"]
BIAS = "none"
TASK_TYPE = "CAUSAL_LM"
#=====================================================
# WEIGHTS AND BIASES CONFIG
#=====================================================