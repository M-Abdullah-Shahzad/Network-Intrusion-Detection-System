# Network Intrusion Detection System (NIDS)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B) ![ML](https://img.shields.io/badge/ML-KNN%20%7C%20Naive%20Bayes%20%7C%20K--Means-success) ![Domain](https://img.shields.io/badge/Domain-Cybersecurity-black)

An interactive Streamlit project for exploring network-traffic classification and anomaly detection using the **UNSW-NB15** dataset. The repository includes K-Means, K-Nearest Neighbors and Naive Bayes experiments, model-training code and a dashboard.

## Project components
- `app.py` — Streamlit interface.
- `train_and_save_models.py` — model training and serialization.
- `requirements.txt` — Python dependencies.
- `models/` — saved model artifacts, if present.
- `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` — dataset files.
- Notebooks for K-Means, KNN, Naive Bayes and model comparison.

## Workflow

```mermaid
flowchart TD
 A[UNSW-NB15 traffic records] --> B[Preprocessing and feature preparation]
 B --> C[Model training or loading]
 C --> D[KNN classification]
 C --> E[Naive Bayes classification]
 C --> F[K-Means clustering]
 D --> G[Prediction and evaluation]
 E --> G
 F --> G
 G --> H[Streamlit dashboard]
 H --> I[Analyst reviews results]
```

## Requirements
- Python 3.9+ (confirm compatibility with pinned dependencies).
- Dataset files in the paths expected by the scripts.
- Saved model files, or run the training script first.

## Install

```bash
git clone https://github.com/M-Abdullah-Shahzad/Network-Intrusion-Detection-System.git
cd Network-Intrusion-Detection-System
python -m venv .venv
```

Activate:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train and run

If model artifacts are not already available:

```bash
python train_and_save_models.py
```

Launch the dashboard:

```bash
streamlit run app.py
```

## Test and validation checklist

No standalone test command is documented. Suggested checks:

| Test | Expected result |
|---|---|
| Dataset loading | Training and test CSVs load from configured paths |
| Preprocessing | Feature columns and encodings are consistent |
| Training | Each configured estimator completes fitting |
| Model persistence | Expected artifacts are written/read from `models/` |
| Inference | Dashboard returns a prediction for valid input |
| Evaluation | Confusion matrix and class metrics can be inspected |
| Invalid input | Missing or malformed values are handled clearly |

Do not report accuracy or detection rates unless reproduced using the held-out test set. Avoid training/evaluating on the same records.

## Security and limitations
This is an educational ML demonstration, not a live network sensor or production intrusion prevention system. Dataset distributions may differ from real network traffic. False positives and false negatives require analyst review.

## License
No license is declared.
