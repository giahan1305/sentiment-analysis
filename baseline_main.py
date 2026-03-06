from src.data import load_data
from src.preprocess import split_dataset, tokenize_dataset
from src.baseline import evaluate_baseline


def main():

    train_dataset, test_dataset = load_data()

    train_dataset, val_dataset = split_dataset(train_dataset)

    train_dataset = tokenize_dataset(train_dataset)
    val_dataset = tokenize_dataset(val_dataset)

    evaluate_baseline(val_dataset)


if __name__ == "__main__":
    main()