from datasets import load_dataset
def load_train_dataset(dataset,split="train"):
    train_dataset = load_dataset(dataset,split=split)
    return train_dataset
def load_val_dataset(dataset,split="val"):
    val_dataset = load_dataset(dataset,split=split)
    return val_dataset
def load_test_dataset(dataset,split="test"):
    test_dataset = load_dataset(dataset,split=split)
    return test_dataset