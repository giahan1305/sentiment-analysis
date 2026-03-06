import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification


LABEL_MAP = {
    0: "Negative 😡",
    1: "Neutral 😐",
    2: "Positive 😊"
}


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

tokenizer = AutoTokenizer.from_pretrained("checkpoints/best_model")

model = AutoModelForSequenceClassification.from_pretrained(
    "checkpoints/best_model"
)

model.to(device)
model.eval()


def predict(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():

        outputs = model(**inputs)

        logits = outputs.logits

        pred = torch.argmax(logits, dim=1).item()

    return LABEL_MAP[pred]


interface = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        lines=3,
        placeholder="Nhập câu tiếng Việt..."
    ),
    outputs="text",
    title="Phân tích cảm xúc tiếng Việt",
    description="Mô hình PhoBERT fine-tune để phân loại cảm xúc"
)
interface.launch()