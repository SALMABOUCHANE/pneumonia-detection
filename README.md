<div align="center">

# 🫁 Pneumonia Detection from Chest X-Rays

**An AI-powered diagnostic assistant built with ResNet18 and Streamlit**

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

*Upload a chest X-ray. Get an instant AI-powered classification in seconds.*

</div>

---

## ✨ What Is This?

This project uses a fine-tuned **ResNet18** convolutional neural network to classify chest X-ray images as either **NORMAL** or **PNEUMONIA**. It ships with a clean **Streamlit web interface** — no coding required to run predictions.

Trained on the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle.

---

## 📊 Model Performance

| Metric | Score |
|:-------|------:|
| Accuracy | **89.26%** |
| Precision | **86.62%** |
| Recall | **97.95%** |
| F1-Score | **91.94%** |
| AUC-ROC | **0.9683** |

> High recall (97.95%) means the model is highly sensitive to pneumonia cases — minimizing dangerous false negatives.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/pneumonia-detection.git
cd pneumonia-detection

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run pneumonia_app.py
```

Then open your browser at **`http://localhost:8501`** — that's it.

---

## 🖥️ Web App Features

- **Drag-and-drop upload** — supports JPG, JPEG, and PNG
- **Real-time prediction** — instant NORMAL / PNEUMONIA classification
- **Confidence scores** — visual progress bars for both classes
- **Model metrics** — displayed in the sidebar for transparency
- **Color-coded results** — green for normal, red for pneumonia

---

## 📁 Project Structure

```
pneumonia_detection/
│
├── pneumonia_app.py                    # Streamlit web application
├── pneumonia_model.py                  # Model architecture (Keras/TF)
├── train_pneumonia.py                  # Training script (TensorFlow)
├── train_pneumonia_pytorch.py          # Training script (PyTorch) ✅
├── pneumonia_detection_colab.ipynb     # Google Colab notebook
│
├── requirements.txt                    # Python dependencies
├── README.md                           # You are here
│
└── pneumonia_results/                  # Saved outputs from training
    ├── pneumonia_model_best.pth        # Best checkpoint (by val loss)
    ├── pneumonia_model_final.pth       # Final epoch checkpoint
    ├── confusion_matrix.png            # Confusion matrix plot
    ├── roc_curve.png                   # ROC curve plot
    ├── training_history.png            # Loss & accuracy curves
    └── evaluation_report.txt          # Full evaluation metrics
```

---

## 🧠 How It Works

```
Input X-Ray Image
       ↓
  Preprocessing
  (Resize → Normalize)
       ↓
  ResNet18 Backbone
  (pretrained on ImageNet,
   fine-tuned on chest X-rays)
       ↓
  Binary Classifier
       ↓
  NORMAL or PNEUMONIA
  + Confidence Score
```

The model was fine-tuned using **transfer learning** — the ResNet18 backbone (pretrained on ImageNet) was adapted to the medical imaging domain using the Kaggle chest X-ray dataset (~5,800 images).

---

## 🏋️ Training Your Own Model

```bash
# PyTorch (recommended)
python train_pneumonia_pytorch.py

# TensorFlow/Keras
python train_pneumonia.py
```

Or use the **[Google Colab notebook](pneumonia_detection_colab.ipynb)** for free GPU access.

---

## 📦 Dependencies

| Package | Purpose |
|:--------|:--------|
| `torch` / `torchvision` | Model architecture & training |
| `streamlit` | Web interface |
| `Pillow` | Image loading |
| `numpy` | Array operations |
| `scikit-learn` | Evaluation metrics |
| `matplotlib` | Visualization |

Install all at once: `pip install -r requirements.txt`

---

## ⚠️ Disclaimer

> **This tool is for educational and research purposes only.**
> It is NOT intended to be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified and licensed healthcare provider for any medical concerns.

---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Made with ❤️ and a lot of X-rays

</div>