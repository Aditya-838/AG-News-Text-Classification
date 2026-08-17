# AG News Text Classification using RNNs, Transformers and Zero-Shot Learning

## Overview

This project evaluates multiple Natural Language Processing (NLP) approaches for multi-class news article classification using the AG News dataset.

The project compares recurrent neural networks, Transformer-based models, and zero-shot classification using the same test dataset.

The following approaches are implemented:

- Bidirectional GRU with pretrained Google News Word2Vec embeddings
- Bidirectional GRU with fine-tuned Word2Vec embeddings
- Fine-tuned DistilBERT
- BERT with Masked Language Modeling (MLM) followed by classification fine-tuning
- Zero-shot classification using BART-MNLI

---

## Dataset

**AG News Dataset**

Source: https://huggingface.co/datasets/wangrongsheng/ag_news

The dataset contains four news categories:

| Label | Category |
|------:|----------|
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

Dataset size:

- 120,000 training samples
- 7,600 test samples

All models are evaluated on the AG News test dataset.

---

## Models

### 1. GRU + Word2Vec

A Bidirectional GRU-based Recurrent Neural Network (RNN) is used for classification.

Two embedding approaches are compared:

**Pretrained Word2Vec**
- Google News Word2Vec embeddings
- 300-dimensional embeddings
- Embeddings kept frozen during classifier training

**Fine-Tuned Word2Vec**
- Word2Vec trained on the AG News training corpus
- Skip-gram architecture
- 300-dimensional embeddings
- Embeddings fine-tuned during classification training

### 2. DistilBERT

`distilbert-base-uncased` is fine-tuned directly on the AG News classification task.

### 3. BERT + Masked Language Modeling

A two-stage BERT approach is implemented:

1. BERT is adapted to the AG News text using Masked Language Modeling (MLM).
2. The resulting model is fine-tuned for the four-class classification task.

Model:

`bert-base-uncased`

### 4. BART-MNLI Zero-Shot Classification

`facebook/bart-large-mnli` is used for zero-shot classification.

No AG News-specific fine-tuning is performed. The model is given the four AG News categories and predicts the most likely category for each article.

---

## Results

| Model | Approach | Test Accuracy |
|---|---|---:|
| GRU + Pretrained Word2Vec | RNN | **90.42%** |
| GRU + Fine-Tuned Word2Vec | RNN | **91.09%** |
| DistilBERT | Transformer | **94.61%** |
| BERT + MLM + Classification | Transformer | **94.71%** |
| BART-MNLI | Zero-Shot | **67.14%** |

---

## Key Findings

- Fine-tuning Word2Vec improved the GRU classifier from 90.42% to 91.09% test accuracy.
- Transformer-based approaches achieved higher accuracy than the GRU-based approaches.
- BERT with MLM followed by classification achieved the highest test accuracy at 94.71%.
- The improvement of BERT-MLM over DistilBERT was 0.10 percentage points.
- Zero-shot BART-MNLI achieved 67.14% without task-specific training.
- For this dataset, supervised fine-tuning provided substantially better classification performance than zero-shot classification.

---

## Fine-Tuning vs. Zero-Shot Classification

Fine-tuning is advantageous when labeled data is available and high classification accuracy is important.

Zero-shot classification eliminates task-specific training and can be useful when labeled training data is unavailable. However, on this AG News classification task, the zero-shot approach performed substantially below the fine-tuned models.

---

## Repository Structure

```text
ag-news-text-classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── 01_GRU_Word2Vec.ipynb
├── 02_DistilBERT_BERT_MLM.ipynb
└── 03_BART_MNLI_ZeroShot.ipynb
```

---

## Running the Project

The notebooks are independent experiments and can be run separately.

For following the project structure, the recommended order is:

1. `01_GRU_Word2Vec.ipynb`
2. `02_DistilBERT_BERT_MLM.ipynb`
3. `03_BART_MNLI_ZeroShot.ipynb`

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Gensim
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Weights & Biases

---

## Author

**Aditya Penmetsa**
