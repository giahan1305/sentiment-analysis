from datasets import load_dataset

def load_data():

    dataset = load_dataset(
        "uitnlp/vietnamese_students_feedback",
        cache_dir="./data"
    )

    dataset = dataset.rename_column("sentence", "text")
    dataset = dataset.rename_column("sentiment", "label")

    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    return train_dataset, test_dataset