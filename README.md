# Vietnamese Sentiment Analysis using PhoBERT

This project implements a **Vietnamese Sentiment Analysis system** using the PhoBERT transformer model.
The model is fine-tuned on Vietnamese text to classify sentiment into three categories: **Negative, Neutral, Positive**.

The project includes:

* Traditional Machine Learning baseline
* Transformer baseline
* Fine-tuned transformer model
* Evaluation with multiple metrics
* Interactive web interface using Gradio

---

# 🚀 Features

* Vietnamese sentiment classification
* Fine-tuning PhoBERT for sentiment analysis
* Multiple baselines for comparison
* Evaluation metrics:

  * Accuracy
  * Precision
  * Recall
  * F1-score
  * Confusion Matrix
* Interactive **Gradio web interface**
* GPU training with PyTorch

---

# 📊 Sentiment Labels

| Label | Meaning  |
| ----- | -------- |
| 0     | Negative |
| 1     | Neutral  |
| 2     | Positive |

Example:

Input

```
Giảng viên rất nhiệt tình
```

Output

```
Positive
```

---

# 🧠 Model

This project uses the **PhoBERT Base model**.

PhoBERT is a transformer-based language model specifically designed for the Vietnamese language.

Frameworks used:

* PyTorch
* Hugging Face Transformers
* Scikit-learn
* Gradio

---

# 📚 Dataset

Dataset used:

**UIT-VSFC (Vietnamese Students' Feedback Corpus)**

This dataset contains Vietnamese student feedback labeled with sentiment categories.

Classes:

* Positive
* Neutral
* Negative

---

# 📈 Experiment Results

Three models were evaluated:

| Model                        | Accuracy   | Precision  | Recall     | F1-score   |
| ---------------------------- | ---------- | ---------- | ---------- | ---------- |
| PhoBERT (no fine-tuning)     | 0.4024     | 0.3581     | 0.3963     | 0.2499     |
| TF-IDF + Logistic Regression | 0.9038     | 0.8701     | 0.6776     | 0.7006     |
| PhoBERT (fine-tuned)         | **0.9309** | **0.8470** | **0.8067** | **0.8241** |

### Key Observations

* The pretrained PhoBERT model without fine-tuning performs poorly on this task.
* Traditional ML (TF-IDF + Logistic Regression) performs surprisingly well.
* Fine-tuning PhoBERT significantly improves performance and achieves the best results.

---

# 📊 Confusion Matrices

## PhoBERT (No Fine-tuning)

```
[[  2 130 412]
 [  0  20  32]
 [  2 107 438]]
```

## TF-IDF + Logistic Regression

```
[[514   1  29]
 [ 31   8  13]
 [ 35   1 511]]
```

## PhoBERT Fine-tuned

```
[[515   5  24]
 [ 11  27  14]
 [ 16   9 522]]
```

---

# 🏗 Project Structure

```
sentiment-analysis-phobert

data/

src/
data.py
preprocess.py
train.py
baseline.py
baseline_tfidf.py
predict.py

checkpoints/
best_model/

main.py
baseline_main.py
baseline_tfidf_main.py
gradio_app.py

README.md
```

---

# ⚙️ Installation

Clone the repository

```
git clone https://github.com/yourusername/vietnamese-sentiment-phobert.git
cd vietnamese-sentiment-phobert
```

Install dependencies

```
pip install -r requirements.txt
```

or using uv

```
uv sync
```

---

# 🏋️ Training the Model

To fine-tune PhoBERT:

```
python main.py
```

The best model will be saved in

```
checkpoints/best_model
```

---

# 📊 Running Baselines

### PhoBERT Baseline (no fine-tuning)

```
python baseline_main.py
```

### TF-IDF + Logistic Regression

```
python baseline_tfidf_main.py
```

---

# 🔮 Prediction (CLI)

Run prediction from terminal:

```
python predict_main.py
```

Example:

```
Enter text: giảng viên dạy rất dễ hiểu
Sentiment: Positive
```

---

# 🖥 Web Interface (Gradio)

Run the Gradio UI:

```
python gradio_app.py
```

Open in browser:

```
http://127.0.0.1:7860
```

Example usage:

Input

```
Giảng viên dạy rất dễ hiểu
```

Output

```
Positive
```

---

# 🛠 Technologies Used

* Python
* PyTorch
* Hugging Face Transformers
* Scikit-learn
* Gradio

---

# 📌 Future Improvements

Possible improvements:

* Larger Vietnamese datasets
* Hyperparameter tuning
* Better preprocessing
* Deploy model as API
* Deploy web app online

---

# 👨‍💻 Author

Vietnamese Sentiment Analysis Project
