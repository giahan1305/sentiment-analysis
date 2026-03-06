from src.data import load_data
from src.preprocess import split_dataset
from src.baseline_tfidf import run_tfidf_baseline


def main():

    train_dataset, test_dataset = load_data()

    train_dataset, val_dataset = split_dataset(train_dataset)

    run_tfidf_baseline(train_dataset, val_dataset)


if __name__ == "__main__":
    main()