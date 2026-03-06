from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def run_tfidf_baseline(train_dataset, val_dataset):

    print("\n===== TF-IDF + Logistic Regression Baseline =====")

    train_texts = train_dataset["text"]
    train_labels = train_dataset["label"]

    val_texts = val_dataset["text"]
    val_labels = val_dataset["label"]

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2)
    )

    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, train_labels)

    preds = model.predict(X_val)

    accuracy = accuracy_score(val_labels, preds)
    precision = precision_score(val_labels, preds, average="macro")
    recall = recall_score(val_labels, preds, average="macro")
    f1 = f1_score(val_labels, preds, average="macro")

    cm = confusion_matrix(val_labels, preds)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)