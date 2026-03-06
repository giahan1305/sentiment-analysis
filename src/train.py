import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)
from tqdm import tqdm


def create_dataloaders(train_dataset, val_dataset, batch_size=8):

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        pin_memory=True
    )

    return train_loader, val_loader


def load_model():

    model = AutoModelForSequenceClassification.from_pretrained(
        "vinai/phobert-base",
        num_labels=3
    )

    return model


def train_one_epoch(model, train_loader, optimizer, device):

    model.train()
    total_loss = 0

    for batch in tqdm(train_loader):

        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        optimizer.step()

    return total_loss / len(train_loader)


def evaluate(model, val_loader, device):

    model.eval()

    preds = []
    true_labels = []

    with torch.no_grad():

        for batch in tqdm(val_loader):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits
            predictions = torch.argmax(logits, dim=1)

            preds.extend(predictions.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(true_labels, preds)

    precision = precision_score(
        true_labels,
        preds,
        average="macro"
    )

    recall = recall_score(
        true_labels,
        preds,
        average="macro"
    )

    f1 = f1_score(
        true_labels,
        preds,
        average="macro"
    )

    cm = confusion_matrix(true_labels, preds)

    return accuracy, precision, recall, f1, cm


def train_model(train_dataset, val_dataset, tokenizer, epochs=3, batch_size=8):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    train_loader, val_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        batch_size
    )

    model = load_model()
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)

    os.makedirs("checkpoints", exist_ok=True)

    best_f1 = 0

    for epoch in range(epochs):

        print(f"\nEpoch {epoch+1}/{epochs}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        accuracy, precision, recall, f1, cm = evaluate(
            model,
            val_loader,
            device
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"Validation F1-score: {f1:.4f}")

        print("Confusion Matrix:")
        print(cm)

        # save best model
        if f1 > best_f1:

            best_f1 = f1

            print("Saving best model...")

            model.save_pretrained("checkpoints/best_model")
            tokenizer.save_pretrained("checkpoints/best_model")

    return model