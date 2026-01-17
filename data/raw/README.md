# Raw Datasets

This directory is expected to contain the raw datasets used during training and evaluation.
Due to licensing restrictions, **no datasets are included in this repository**.

All datasets used in this project were obtained from **Kaggle** and must be downloaded manually by the user.

---

## Expected Directory Structure
```
data/raw/
├── fer2013/
│ ├── train/
│ │ ├── angry/
│ │ ├── disgust/
│ │ ├── fear/
│ │ ├── happy/
│ │ ├── neutral/
│ │ ├── sad/
│ │ └── surprise/
│ └── test/
│   └── (same class structure)
│
├── affectnet_balanced/
│ └── train/
│   └── (balanced subset, same class structure)
│
└── raf-db/
  └── test/
    └── (same class structure)
```

---

## Dataset Sources

### FER-2013
- **Source:** Kaggle  
  https://www.kaggle.com/datasets/msambare/fer2013
- **Usage:**
  - Primary training and validation dataset
  - Backbone pretraining and fine-tuning
- **Notes:**
  - Posed facial expressions
  - Strong class imbalance (notably *disgust*)
  - Clean, lab-like conditions

---

### AffectNet (Balanced Subset)
- **Source:** Kaggle  
  https://www.kaggle.com/datasets/dollyprajapati182/balanced-affectnet
- **Usage:**
  - Multi-dataset fine-tuning
  - Improve robustness and representation diversity
- **Notes:**
  - Only a **balanced subset** is required
  - More realistic facial expressions
  - Greater diversity in pose, lighting, and demographics
  - Not redistributed due to license constraints

---

### RAF-DB
- **Source:** Kaggle  
  https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset
- **Usage:**
  - **Evaluation only**
  - No training or fine-tuning
  - BatchNorm statistics adapted at inference time
- **Notes:**
  - Significant annotation ambiguity
  - Strong domain shift relative to FER-2013
  - Used to assess real-world generalization

---

## Important Notes

- All datasets must be placed **locally** and are excluded via `.gitignore`
- Class ordering must be consistent across all datasets:

