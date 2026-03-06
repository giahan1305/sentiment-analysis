from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")


def load_tokenizer():
    return tokenizer


def split_dataset(train_dataset):

    split_dataset = train_dataset.train_test_split(
        test_size=0.1,
        seed=42
    )

    return split_dataset["train"], split_dataset["test"]


def tokenize_dataset(dataset):

    def tokenize_function(example):

        return tokenizer(
            example["text"],
            padding="max_length",
            truncation=True,
            max_length=128
        )

    dataset = dataset.map(tokenize_function, batched=True)

    dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )

    return dataset