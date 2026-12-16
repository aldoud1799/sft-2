from datasets import load_dataset

dataset = load_dataset(
    "parquet",
    data_files={
        "train": "../capybara_files/data/test-00000-of-00001.parquet"
    }
)

print(dataset)