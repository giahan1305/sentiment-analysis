from src.predict import SentimentPredictor


def main():

    predictor = SentimentPredictor()

    while True:

        text = input("\nEnter text (type 'quit' to exit): ")

        if text.lower() == "quit":
            break

        result = predictor.predict(text)

        print("Sentiment:", result)


if __name__ == "__main__":
    main()