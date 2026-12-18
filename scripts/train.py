#=====================================================
# IMPORTS
#=====================================================
from transformers.trainer_utils import get_last_checkpoint
from src.config import *
from src.dataset import *
from src.model import *
from src.peft_config import *
from src.trainer import *
import os
#=====================================================
# LOAD MODEL AND TOKENIZER
#=====================================================
model = load_model(MODEL_NAME)
tokenizer = load_tokenizer(MODEL_NAME)
tokenizer.chat_template = """
{% for message in messages %}
{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}
{% endfor %}
{% if add_generation_prompt %}
{{ '<|im_start|>assistant\n' }}
{% endif %}
"""

model.config.pad_token_id = (
        tokenizer.pad_token_id
    )
    

#=====================================================
# LOAD DATASET/S SPLIT/S
#=====================================================
train_dataset = load_train_dataset(DATASET_NAME)
test_dataset = load_test_dataset(DATASET_NAME)


#=====================================================
# CREATE ARGS AND TRAINER
#=====================================================
training_args = create_training_args(max_steps=MAX_STEPS,max_length=MAX_LENGTH,train_batch=TRAIN_BATCH,eval_batch=EVAL_BATCH,accum_steps=GRAD_ACUM,
                                     num_epochs=NUM_EPOCHES,logging_steps=LOGGING_STEPS,save_strategy=SAVE_STRATEGY,save_steps=SAVE_STEPS,save_total_limit=SAVE_TOTAL_LIMIT,
                                     eval_strategy=EVAL_STRATEGY,eval_steps=EVAL_STEPS,lr=LEARNIG_RATE,weight_decay=WEIGHT_DECAY,bf16=BF16,fp16=FP16,
                                     lr_schedular_type=LR_SCHEDULAR_TYPE,warmup_steps=WARMUP_STEPS,warmup_ratio=WARMUP_RATIO,
                                     gradient_checkpointing=GRADIENT_CHECKPOINTING,gradient_checkpointing_kwargs=GRADIENT_CHECKPOINTING_KWARGS)

lora_config = create_lora_config(r=R,lora_alpha=LORA_ALPHA,lora_dropout=LORA_DROPOUT,target_modules=TARGET_MODULES,bias=BIAS,task_type=TASK_TYPE)

trainer = create_trainer(model=model,args=training_args,train_dataset=train_dataset,eval_dataset=test_dataset,processing_class=tokenizer,peft_config=lora_config)

#=====================================================
# CHECKPOINTING AND STARTING TRAINING
#=====================================================
# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Check for existing training checkpoints
last_checkpoint = get_last_checkpoint(OUTPUT_DIR)

if last_checkpoint:
    training_result = trainer.train(resume_from_checkpoint=last_checkpoint)
else:
    training_result = trainer.train()

model_output_dir = os.path.join(OUTPUT_DIR,f"model-step{trainer.state_global_step}")
trainer.save_pretrained(model_output_dir)
print(f"Training Finished and Model is saved at {model_output_dir}")
tokenizer.save_pretrained(model_output_dir)
print(f"Tokenizer is saved at {model_output_dir}")
print(f"Model Metrics: {training_result.metrics}")

#=====================================================
# LOADING THE MODEL AND VALIDATION
#=====================================================