# Facial Emotion Recognition from Images and Video

## 1. Overview

This project implements a **facial emotion recognition system** using deep learning, with a strong emphasis on **generalization**, **dataset bias analysis**, and **cross-dataset evaluation**.  
Rather than optimizing for single-dataset benchmark scores, the project focuses on **realistic performance** and **robust evaluation**.

The final model is obtained via **multi-dataset fine-tuning**, combining **FER-2013** and a **balanced subset of AffectNet** to improve robustness and feature invariance.  
Cross-dataset evaluation is performed on **RAF-DB**, and the system is extended to **video-based emotion analysis with temporal smoothing**.

Key principles:
- Robust project structure
- Cross-platform device handling (CPU / Apple Silicon / NVIDIA GPU)
- Principled evaluation (no data leakage)
- Realistic performance expectations


---

## 2. Project Structure

```
facial-emotion-video-analysis/
├── checkpoints/
│   └── best_model_multidataset.pt
│
├── data/
│   ├── raw/
│   │   └── README.md
│   └── videos/
│
├── outputs/
│
├── src/
│   ├── model.py
│   ├── data_utils.py
│   ├── evaluate.py
│   ├── analyze_errors.py
│   ├── train_multidataset_finetune.py
│   ├── utils/
│   │   └── device.py
│   └── video/
│       ├── face_detector.py
│       ├── emotional_inferencer.py
│       ├── temporal_smoothing.py
│       └── run_video_file.py
│
├── tests/
│   └── sample_face.jpg
│
├── requirements.txt
└── README.md

```

> Datasets and large artifacts are excluded from version control via `.gitignore`.

---
## 3. Methodology
### 3.1. Dataset Preparation

#### FER-2013
- Organized using `ImageFolder` structure
- Emotion classes:
  - angry, disgust, fear, happy, neutral, sad, surprise
- Internal **80/20 train/validation split**
- The held-out split is reported as a **test proxy** for consistency across experiments
- No augmentation on validation or test sets

---

#### RAF-DB (Evaluation Dataset)
- Used **only for evaluation**
- Images manually organized into emotion folders
- No retraining, no weight updates
- BatchNorm statistics adapted at inference time

This strict separation avoids data leakage and reflects real-world generalization.

---

### 3.2. Data Loading & Device Handling

- Centralized dataset paths (robust to working directory)
- ImageNet normalization
- Device-aware DataLoader configuration:
  - `pin_memory = True` only on CUDA
  - `num_workers = 0` on macOS (MPS stability)
- Unified device abstraction:
  - `cuda` → NVIDIA GPU
  - `mps` → Apple Silicon
  - `cpu` → fallback

---

### 3.3. Model Architecture

- Backbone: **EfficientNet-B0** (ImageNet pretrained)
- Custom classification head for 7 emotion classes
- Input resolution: **224 × 224**

#### Design Rationale
EfficientNet-B0 offers the best trade-off between:
- Performance
- Speed
- Memory usage

---

### 3.4. Training Strategy

#### Baseline Training (FER-2013)
- Loss: CrossEntropyLoss
- Optimizer: Adam
- Backbone frozen
- Classifier-only training

**Validation accuracy:** ~43–44%

---

#### Fine-Tuning
- Backbone gradually unfrozen
- Lower learning rate
- Few epochs

**FER-2013 Test Accuracy:** **63.96%**  
This confirmed effective transfer learning with stable convergence.

---

### 3.5. Cross-Dataset Evaluation (RAF-DB)

#### Evaluation Strategy
- Zero-shot evaluation
- No retraining
- BatchNorm statistics adapted to target distribution

#### FER-Only Cross-Dataset Baseline
- RAF-DB Test Accuracy: **~57–58%**
- RAF-DB Test Loss: **~1.29**

This establishes a strong and realistic **FER-only cross-dataset baseline**, given:
- Training exclusively on FER-2013
- Severe semantic ambiguity in RAF-DB
- No target-domain supervision

---

### 3.6. Error Analysis & Class-Level Diagnostics

#### FER-2013
- Strong performance on:
  - happy, neutral, surprise
- Moderate confusion:
  - sad ↔ neutral
  - fear ↔ surprise
- Disgust remains challenging due to low representation

---

#### RAF-DB (Critical Insight)
- Disgust:
  - Recall ≈ 0%
- Fear:
  - Very low recall (~17%)
- Surprise:
  - High precision, very low recall (overly conservative)

Conversely:
- Happy dominates predictions
- Neutral and sad show moderate stability

These failure modes are consistent with known dataset limitations.

---

### 3.7. Attempted Domain Generalization Improvements

#### AffectNet Fine-Tuning
- Balanced subset
- Low learning rate
- Backbone mostly frozen


**Outcome:**
- AffectNet accuracy improved
- FER-2013 and RAF-DB performance degraded

**Conclusion:** Catastrophic forgetting due to distribution mismatch.

---

#### Multi-Dataset Training (FER + AffectNet)

- Approximate ratio: **70% FER / 30% AffectNet**
- FER oversampled to maintain label consistency
- Validation performed on FER-2013 only

**Outcome:**
- FER-2013 accuracy preserved (~63%)
- RAF-DB accuracy plateaued (~57%)

---

#### Class-Weighted & Focal Loss
- Increased weights for:
  - disgust
  - fear
  - surprise
- Focal loss applied with class weighting

**Outcome:**
- Minor minority-class recall gains
- Overall accuracy decreased
- Dominant classes harmed

**Conclusion:** RAF-DB errors are driven by label ambiguity, not class imbalance.

---

### 3.8. Model Selection

The final model selected for this project is:

**`best_model_multidataset.pt`**

Although FER-only training with BatchNorm adaptation yields similar RAF-DB accuracy, multi-dataset training was chosen for **generalization robustness**, not raw score optimization.

BatchNorm adaptation corrects only first- and second-order statistics.  
Multi-dataset training improves **feature invariance**, reduces dataset-specific bias, and provides a stronger foundation for video-based inference.

---

### 3.9. From Images to Video: Temporal Emotion Analysis

#### 1. Frame-by-Frame Inference
Each video frame is processed independently:
1. Face detection
2. Emotion prediction
3. Probability extraction

This introduces temporal noise (label flickering).

---

#### 2. Temporal Smoothing
An exponential moving average is applied over emotion probability vectors:
- Window size: **7 frames** (configurable)
- Operates on class probabilities
- Reduces rapid oscillations

Results:
- Lower flicker
- More stable emotional trajectories
- Improved interpretability

---

#### 3. Video Inference Pipeline

1. Video decoding (OpenCV)
2. Face detection per frame
3. Emotion inference
4. Temporal smoothing
5. Visualization:
   - Bounding box
   - Emotion label + confidence displayed **beside** the face
6. Video export to `outputs/`

All processing is offline and reproducible.

---

## 4. Key Takeaways

- Emotion recognition performance is fundamentally constrained by **label ambiguity**
- Increasing model size alone is unlikely to help
- Cross-dataset evaluation is essential
- Multi-dataset training improves robustness, not necessarily accuracy
- Disgust and fear remain structural failure modes across datasets

---

## 5. Future Directions

- Temporal modeling beyond smoothing (HMM / sequence models)
- Uncertainty-aware prediction
- Facial Action Unit (FACS) modeling
- Emotion trajectories instead of frame-level labels

---

## 6. How to Run 

### 1. Clone the Repository

Clone the repository and move into the project directory:

```bash
git clone https://github.com/GoncaloCravinho/facial-emotion-video-analysis.git
cd facial-emotion-video-analysis
```

### 2. Environment Setup

Create a virtual environment and install the required dependencies:

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
**Windows (PowerShell)**
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

**Important:** Python ≥ 3.9 is required.

### 3. Dataset Setup (Images)
All image datasets must be placed under:

`data/raw/`

Datasets are expected to follow an **ImageFolder-compatible structure**
(one subdirectory per emotion class).

Dataset-specific instructions are provided in:

`data/raw/README.md`

Datasets are intentionally excluded from version control.

### 4. Model Checkpoint
The pretrained model checkpoint is provided in:

`checkpoints/best_model_multidataset.pt`

This model was trained using transfer learning with an EfficientNet-B0 backbone
and multi-dataset fine-tuning.

### 5. Image-Based Evaluation
To run evaluation on image datasets:
```bash
python -m src.evaluate
```

The evaluation pipeline automatically:
- Loads the pretrained checkpoint
- Applies ImageNet normalization
- Selects the best available device (CPU / CUDA / MPS)


### 6. Video-Based Emotion Analysis (MP4)
Place input videos in:

`data/videos/`

Run emotion analysis on a video file:
```bash
python -m src.video.run_video_file
```
**Important:** All scripts are expected to be executed from the project root directory.


The pipeline performs:
- Face detection per frame
- Emotion inference
- Temporal smoothing over class probabilities
- Visualization and video export

Processed video is saved to:

`outputs/video_emotions_multidataset.mp4`

> This pipeline was validated in a clean virtual environment to ensure reproducibility.

---

## 7. Final Note

> *The achieved cross-dataset accuracy (~58%) is in line with results reported for facial emotion recognition models trained without target-domain supervision. Significantly higher accuracies in the literature typically depend on in-domain fine-tuning, label refinement, or additional supervision. These approaches were deliberately avoided in this project in order to preserve a strict generalization setting and provide a realistic benchmark for cross-dataset performance.*

---





