<<<<<<< HEAD
# 🤟 Real-Time ASL Sign Language Detector

> A computer vision project I built to recognize American Sign Language (ASL) alphabet letters in real-time using my webcam — trained entirely on my own hand data.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-orange?style=flat-square&logo=pytorch)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-green?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?style=flat-square&logo=nvidia)
![Accuracy](https://img.shields.io/badge/Accuracy-93.5%25-brightgreen?style=flat-square)

---

## 💡 Why I Built This

I wanted to go beyond the typical CIFAR-10 classification project and build something that actually runs in real-time and solves a real problem. Sign language recognition is a genuinely useful application of computer vision — and I wanted to understand the full ML pipeline from raw data collection all the way to a live inference system running on GPU.

No pre-collected datasets. No pre-trained classifiers. I collected every single training sample myself using my own hands.

---

## 🎥 How It Works

```
Webcam frame (60 FPS)
       ↓
MediaPipe Hands — extracts 21 3D hand landmarks per frame
       ↓
Normalize landmarks relative to wrist (translation + scale invariant)
       ↓
63 features → PyTorch MLP (3 hidden layers) on RTX 4060 GPU
       ↓
Softmax over 26 classes (A–Z)
       ↓
Smoothing buffer (8-frame majority vote) → eliminates flickering
       ↓
Hold detection → letter added to word builder after 20 stable frames
```

The key insight: instead of passing raw images to a CNN (slow, heavy), I extract MediaPipe's 21 hand landmark coordinates (x, y, z) and feed those 63 numbers to a lightweight MLP. This runs at **60 FPS on CPU or GPU** and is robust to lighting conditions.

---

## 🧠 Model Architecture

```
Input (63)
   → Linear(512) + BatchNorm + ReLU + Dropout(0.3)
   → Linear(256) + BatchNorm + ReLU + Dropout(0.2)
   → Linear(128) + BatchNorm + ReLU + Dropout(0.1)
   → Linear(26)  → Softmax
```

**Training details:**
- Optimizer: AdamW with OneCycleLR scheduler
- Mixed precision: FP16 via `torch.cuda.amp` (2x faster on RTX 4060)
- Label smoothing: 0.05
- Early stopping: patience = 12 epochs
- Training time: ~30 seconds on RTX 4060 Laptop GPU

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Overall accuracy | **93.5%** |
| Training samples | 3,901 (150 per letter) |
| Inference speed | **60 FPS** (GPU) |
| Model size | ~2 MB |
| Parameters | ~165K |

**Per-class accuracy:**
```
A: 100%  B: 97%   C: 97%   D: 83%   E: 86%
F: 59%   G: 89%   H: 75%   I: 83%   J: 95%
K: 100%  L: 100%  M: 89%   N: 100%  O: 100%
P: 100%  Q: 100%  R: 100%  S: 100%  T: 100%
U: 100%  V: 95%   W: 75%   X: 95%   Y: 100%
Z: 100%
```
*F, H, W are lower because their hand shapes are visually similar — more training data would improve these.*

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Hand tracking | MediaPipe Hands (21 3D landmarks) |
| ML Framework | PyTorch 2.5 |
| GPU Acceleration | CUDA 12.1 + FP16 mixed precision |
| Camera capture | OpenCV with DirectShow (Windows) |
| UI | Custom OpenCV dark interface |

---

## 🚀 Setup & Usage

### Requirements
- Python 3.11
- NVIDIA GPU with CUDA 12.1 (or CPU)
- Webcam

### Install

```bash
# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install mediapipe==0.10.14 opencv-python numpy scikit-learn pyttsx3
```

### Step 1 — Collect your own training data

```bash
python collect_data.py
```
- Press **A–Z** to start collecting that letter
- Hold your hand sign steady — auto-collects 150 samples per letter
- Press **ESC** when done with all 26 letters

### Step 2 — Train the model

```bash
python train_model.py
```
Trains on GPU in ~30 seconds. Prints per-class accuracy when done.

### Step 3 — Run the detector

```bash
python app.py
```

### Controls

| Key | Action |
|-----|--------|
| `SPACE` | Clear word builder |
| `BACKSPACE` | Delete last letter |
| `ENTER` | Speak the word (text-to-speech) |
| `S` | Save screenshot |
| `Q / ESC` | Quit |

---

## 📁 Project Structure

```
asl-sign-language-detector/
├── app.py              # Live detector — main application
├── model.py            # PyTorch MLP architecture
├── collect_data.py     # Data collection with webcam
├── train_model.py      # GPU training with mixed precision
├── requirements.txt
└── README.md
```

---

## 🔮 What I'd Improve Next

- [ ] Collect more samples for F, H, W to push those to 95%+
- [ ] Add dynamic gesture support (J, Z require motion)
- [ ] Fine-tune on a public ASL dataset for generalization
- [ ] Export model to ONNX for browser deployment

---

## 👤 About

Built by **Rohit Kumar Siripurapu**  
M.S. Computer Science — University of North Texas  
[LinkedIn](https://linkedin.com/in/rohit-siripurapu-931115237) · [GitHub](https://github.com/Rohitsiripurapu)
=======
# asl-sign-language-detector
Real-time ASL alphabet recognition using MediaPipe hand landmarks + PyTorch MLP — 93.5% accuracy, 60 FPS on GPU. Built from scratch with custom training pipeline.
>>>>>>> c60045f1345983b1e29db585410b34e2f35f980b
