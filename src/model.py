from transformers import AutoTokenizer,AutoModelForCausalLM

def load_model(model_name):
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.config.use_cache = False
    return model


def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token == None:
            tokenizer.pad_token = tokenizer.eos_token
    return tokenizer