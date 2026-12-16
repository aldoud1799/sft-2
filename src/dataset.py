from datasets import load_dataset
def load_train_dataset(dataset,split="train"):
    t_dataset = load_dataset(dataset,split=split)

def load_val_dataset(dataset,split="val"):
    val_dataset = load_dataset(dataset,split=split)

def load_test_dataset(dataset,split="test"):
    tst_dataset = load_dataset(dataset,split=split)
