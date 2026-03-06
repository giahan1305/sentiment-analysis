import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


LABEL_MAP = {
    0: "negative",
    1: "neutral",
    2: "positive"
}


class SentimentPredictor:

    def __init__(self, model_path="checkpoints/best_model"):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Device:", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path
        )

        self.model.to(self.device)
        self.model.eval()

    def predict(self, text):

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=128
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():

            outputs = self.model(**inputs)

            logits = outputs.logits

            pred = torch.argmax(logits, dim=1).item()

        return LABEL_MAP[pred]