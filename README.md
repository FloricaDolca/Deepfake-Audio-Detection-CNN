# 🎙️ Deepfake Audio Detection using CNN

Detecting synthetic ("deepfake") audio using a Convolutional Neural Network (CNN) trained on the **ASVspoof2019-LA** dataset.  

---

## 📚 Overview
This project implements a **deep learning-based classifier** that distinguishes *bona-fide* (real) vs *spoofed* (synthetic) audio samples.

It uses:
- **Mel-spectrograms** as acoustic features.
- **CNN** for pattern extraction.
- **Evaluation metrics**: Accuracy, ROC-AUC, EER, Precision–Recall, Confusion Matrix.

---

## 🧠 Model Architecture

The model is a lightweight **2-block CNN** designed for spoof vs. bonafide speech detection,  
with **L2 regularization** and **dropout** to reduce overfitting.

| Layer | Details |
|:------|:---------|
| **Input** | 128 × 109 × 1 Mel-spectrogram |
| **Conv Block 1** | Conv2D (32 filters, 3×3) → BatchNorm → MaxPool |
| **Conv Block 2** | Conv2D (64 filters, 3×3) → BatchNorm → MaxPool |
| **Dense Layer** | 128 units, ReLU activation |
| **Dropout** | 0.5 |
| **Output Layer** | 2 units, Softmax activation |

---

## 🗂️ Dataset
The model is trained on the **ASVspoof2019-LA** dataset, which contains:
- Real (bonafide) and AI-generated (spoof) audio clips.
- 3 partitions:
  - `ASVspoof2019_LA_train/flac`
  - `ASVspoof2019_LA_dev/flac`
  - `ASVspoof2019_LA_eval/flac`

Each set is paired with a protocol file defining speaker IDs and labels.

> 🔗 [Dataset link (ASVspoof2019-LA)](https://datashare.ed.ac.uk/handle/10283/3336)

---
## ⚙️ Preprocessing

1. Convert .flac audio files to Mel-spectrograms (128 Mel bands, 5-second clips).
2. Normalize and store each spectrogram as .npy for faster loading.
3. Pad or truncate all spectrograms to a fixed length of 109 time frames.
---

## 📈 Training & Evaluation

- Optimizer: Adam
- Loss function: Categorical Cross-Entropy
- Batch size: 32
- Early stopping: Based on validation performance
- Evaluation: Performed on the ASVspoof2019-LA eval subset

---

## 📊 Results

| Metric | Value |
|:-------|:------:|
| **Validation Accuracy** | 97.87% |
| **Eval Accuracy** | 91.32% |
| **AUC** | 0.962 |
| **EER** | 0.101 |
| **Average Precision (AP)** | 0.696 |

**Confusion Matrix**
![Confusion Matrix](assets/confusion_matrix.png)

**ROC Curve**
![ROC Curve](assets/roc_curve.png)

---
## 💡 Conclusions

- The CNN achieved **91% accuracy** and **AUC = 0.96** on the ASVspoof2019-LA evaluation set.  
- The model generalizes well for spoof detection with a low **EER (0.10)**.
- These results confirm that simple CNN architectures combined with Mel-spectrogram features can effectively detect synthetic or AI-generated speech.
---

## ⚙️ Installation

Clone the repository and install the dependencies:
```bash
# 1. Clone the repo
git clone https://github.com/FloricaDolca/Deepfake-Audio-Detection-CNN.git
cd Deepfake-Audio-Detection-CNN

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open notebook
jupyter notebook notebook/CNN-Deepfake.ipynb
```
Ensure you download the ASVspoof2019-LA dataset and place it under **data/LA/** with the following structure:
```text
data/
 └── LA/
     ├── ASVspoof2019_LA_train/
     ├── ASVspoof2019_LA_dev/
     ├── ASVspoof2019_LA_eval/
     └── ASVspoof2019_LA_cm_protocols/

```
---
## 📁 Project Structure
```text
Deepfake-Audio-Detection-CNN/
├── README.md                  # Project overview and instructions
├── requirements.txt           # Python dependencies
├── data/                      # Dataset root (user downloads ASVspoof2019-LA here)
│   └── LA/
│       ├── ASVspoof2019_LA_train/flac
│       ├── ASVspoof2019_LA_dev/flac
│       ├── ASVspoof2019_LA_eval/flac
│       └── ASVspoof2019_LA_cm_protocols/
├── checkpoints/               # Saved model weights (best_model.h5)
├── logs/                      # Training logs
│   └── training_log.csv
├── notebook/                      # Jupyter notebooks for training/evaluation
│   └── CNN_Deepfake.ipynb            
└── assets/                   # Plots and visualizations

```