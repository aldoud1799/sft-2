from trl import SFTTrainer,SFTConfig

def create_training_args(
        max_steps,max_length,train_batch,eval_batch,accum_steps,num_epochs,logging_steps,
        save_strategy,save_steps,save_total_limit,eval_strategy,eval_steps,lr,weight_decay,
        bf16,fp16,lr_schedular_type,warmup_steps,warmup_ratio,gradient_checkpointing,gradient_checkpointing_kwargs,
):
    training_args = SFTConfig(
        max_steps=max_steps,max_length=max_length,per_device_train_batch_size=train_batch,per_device_eval_batch_size=eval_batch,gradient_accumulation_steps=accum_steps,
        num_train_epochs=num_epochs,logging_steps=logging_steps,save_strategy=save_strategy,save_steps=save_steps,save_total_limit=save_total_limit,
        eval_strategy=eval_strategy,eval_steps=eval_steps,learning_rate=lr,weight_decay=weight_decay,
        bf16=bf16,fp16=fp16,lr_scheduler_type=lr_schedular_type,warmup_steps=warmup_steps,warmup_ratio=warmup_ratio,
        gradient_checkpointing=gradient_checkpointing,gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
    )
    return training_args

def create_trainer(model,args,train_dataset,eval_dataset,processing_class,peft_config):
    trainer = SFTTrainer(
        model=model,args=args,train_dataset=train_dataset,eval_dataset=eval_dataset,processing_class=processing_class,
        peft_config=peft_config
    )
    return trainer