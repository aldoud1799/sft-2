#=====================================================
# MODEL NAME , DATASET AND OUTPUT DIRECTORY
#=====================================================

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"

DATASET_NAME = "trl-lib/Capybara"

OUTPUT_DIR = "C:\Users\PC\Desktop\Training\SFT\runs\SmolLM2-135M"

#=====================================================
# TRAINING ARGS
#=====================================================
MAX_LENGTH = 1024
TRAIN_BATCH =16
EVAL_BATCH =16
MAX_STEPS =-1
GRAD_ACUM =4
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

#=====================================================
# LORA CONFIG
#=====================================================
R= 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
TARGET_MODULES= ["attn.q_proj","attn.k_proj","attn.v_proj","attn.o_proj",
                 ".mlp.gate_proj",".mlp.up_proj",".mlp.down_proj"]
BIAS = None
TASK_TYPE = "Causal_LM"
#=====================================================
# WEIGHTS AND BIASES CONFIG
#=====================================================