import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from tqdm import tqdm


def evaluate_baseline(val_dataset, batch_size=8):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        "vinai/phobert-base",
        num_labels=3
    )

    model.to(device)
    model.eval()

    preds = []
    labels = []

    with torch.no_grad():

        for batch in tqdm(val_loader):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits
            predictions = torch.argmax(logits, dim=1)

            preds.extend(predictions.cpu().numpy())
            labels.extend(y.cpu().numpy())

    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average="macro")
    recall = recall_score(labels, preds, average="macro")
    f1 = f1_score(labels, preds, average="macro")

    cm = confusion_matrix(labels, preds)

    print("\n===== BASELINE RESULT =====")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)