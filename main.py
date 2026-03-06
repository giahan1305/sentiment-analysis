from src.data import load_data
from src.preprocess import split_dataset, tokenize_dataset, load_tokenizer
from src.train import train_model


def main():

    # load dataset
    train_dataset, test_dataset = load_data()

    # split validation
    train_dataset, val_dataset = split_dataset(train_dataset)

    # load tokenizer
    tokenizer = load_tokenizer()

    # tokenize dataset
    train_dataset = tokenize_dataset(train_dataset)
    val_dataset = tokenize_dataset(val_dataset)

    # train model
    model = train_model(
        train_dataset,
        val_dataset,
        tokenizer,
        epochs=3
    )


if __name__ == "__main__":
    main()