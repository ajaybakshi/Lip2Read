# Lip2Read Project - Complete Session Summary
**Date:** December 15, 2025, 1:25 PM - 4:05 PM IST  
**Duration:** ~2.5 hours  
**Status:** ✅ Phase 1-3 Complete, Ready for Improvements

---

## 🎯 Project Overview

Built a **complete lip-reading AI system** that:
- Extracts lip landmarks from silent videos using MediaPipe
- Trains a Bidirectional LSTM to predict visemes (visual phonemes)
- Achieved **84% overall accuracy** on GRID corpus

**Tech Stack:**
- Python 3.9
- MediaPipe (face mesh detection)
- TensorFlow/Keras (LSTM model)
- OpenCV (video processing)
- HDF5 (dataset storage)

---

## ✅ Major Accomplishments

### 1. Dataset Processing (GRID Corpus)
- ✅ Processed **2000 videos** from GRID dataset
- ✅ Extracted **149,995 frames** of lip landmarks
- ✅ **40 lip landmarks × 3D coordinates** per frame
- ✅ Mapped words to **14 viseme classes**
- ✅ Dataset size: 71.17 MB (HDF5 format)

### 2. Critical Breakthrough: MPG Codec Issue
**Problem:** MediaPipe couldn't detect faces in GRID `.mpg` video frames

**Solution:** Two-step extraction process
1. Extract all frames from MPG → Save as JPG
2. Process saved JPG files with MediaPipe
3. Clean up temp frames

**Result:** 100% face detection rate (vs 0% direct processing)

**File:** `src/data/extract_landmarks_grid_twostep.py`

### 3. Word-Level Alignment Handling
**Problem:** GRID provides word-level alignments, not phoneme-level

**Solution:** Created direct word-to-viseme mapping
- Mapped 31 GRID vocabulary words to visemes
- Handles unknown words gracefully (defaults to silence)

**File:** `src/utils/grid_word_to_viseme.py`

### 4. Model Training
**Architecture:**
- Input: (75 frames, 40 landmarks, 3 coords)
- 2× Bidirectional LSTM (128 + 64 units)
- Dropout (0.3)
- TimeDistributed Dense (14 classes)
- **Total parameters:** 421,134

**Training:**
- 1600 train / 400 validation videos
- Sample weights to handle class imbalance
- Early stopping (stopped at epoch 8)
- **Training accuracy:** 83.11%
- **Validation accuracy:** 83.21%

**Files:**
- `src/models/simple_frame_classifier.py`
- `src/train.py`
- `models/best_model.keras` (saved)

---

## 📊 Current Performance (Evaluation)

### Overall: 84.51% accuracy

### Per-Viseme Breakdown:

| Viseme | Description | Accuracy | Frames | Status |
|--------|------------|----------|--------|--------|
| 0 | Silence | **92.61%** | 13,160 | ✅ Excellent |
| 9 | R-colored | **89.74%** | 78 | ✅ Excellent |
| 2 | F/V lips-teeth | **77.78%** | 45 | ✅ Good |
| 11 | Open vowels | 56.52% | 23 | 🟡 Moderate |
| 5 | K/G back tongue | 43.45% | 290 | 🟡 Moderate |
| 6 | S/Z hissing | 37.00% | 619 | 🟡 Moderate |
| 8 | W lip rounding | 7.55% | 212 | ❌ Poor |
| 1 | P/B/M lips together | **0.00%** | 244 | ❌ Failed |
| 4 | T/D/N/L tongue-alveolar | **0.00%** | 292 | ❌ Failed |
| 13 | Closed vowels | **0.00%** | 37 | ❌ Failed |

### Key Issues Identified:
1. **Severe class imbalance** (89% silence)
2. **Visual similarity** between visemes causes confusion
3. **Limited training data** for rare visemes
4. Model overfits on predicting silence

---

## 🗂️ Project Structure

Lip2Read/
├── data/
│ ├── raw/GRID/ # Original 2000 videos
│ │ └── s*/
│ │ ├── video/mpg_6000/.mpg
│ │ └── align/.align
│ └── processed/
│ └── landmarks_grid.h5 # ✅ 71MB dataset
│
├── src/
│ ├── data/
│ │ ├── extract_landmarks_grid_twostep.py # ✅ Working extraction
│ │ ├── inspect_data.py # ✅ Dataset verification
│ │ └── evaluate_model.py # ✅ Per-class evaluation
│ │
│ ├── models/
│ │ └── simple_frame_classifier.py # ✅ Bi-LSTM architecture
│ │
│ ├── utils/
│ │ └── grid_word_to_viseme.py # ✅ Word→Viseme mapping
│ │
│ └── train.py # ✅ Training pipeline
│
├── models/
│ ├── best_model.keras # ✅ Best validation model
│ └── final_model.keras # ✅ Final epoch model
│
├── venv_lip2read/ # Python 3.9 environment
└── requirements.txt

text

---

## 🔧 Environment Setup

**Active Environment:** `venv_lip2read` (Python 3.9)

**Key Dependencies:**
opencv-python
mediapipe
tensorflow
h5py
tqdm
numpy
scipy
scikit-learn

text

**Activation:**
source venv_lip2read/bin/activate

text

---

## 💡 Technical Solutions & Debugging

### Issue 1: MediaPipe Face Detection Failure
**Symptom:** 0% detection on GRID MPG files  
**Root cause:** Old MPG codec incompatible with MediaPipe  
**Solution:** Two-step extraction (MPG → JPG → Process)

### Issue 2: Parse Align File Errors
**Symptom:** "Unknown phoneme 'bin'" errors  
**Root cause:** GRID uses word-level alignments, not phonemes  
**Solution:** Created `grid_word_to_viseme.py` with word mappings

### Issue 3: Python Version Incompatibility
**Symptom:** MediaPipe won't install on Python 3.7  
**Root cause:** MediaPipe requires Python 3.8+  
**Solution:** Created new venv with Python 3.9

### Issue 4: Class Weight Error in Training
**Symptom:** "Dimensions must be equal" error with class_weight  
**Root cause:** class_weight doesn't work with sequence models  
**Solution:** Compute sample_weight per timestep instead

### Issue 5: Inhomogeneous Array Shape
**Symptom:** "inhomogeneous shape" when loading videos  
**Root cause:** Videos have 74-75 frames (not uniform)  
**Solution:** Pad all sequences to 75 frames

---

## 📈 Next Steps: Option A + B Plan

### **Phase 3b: Model Improvements** (2-3 hours)

#### 1. Implement Focal Loss
**Why:** Better handles class imbalance than sample weights  
**Expected improvement:** 0% visemes → 30-40% accuracy

Create: src/utils/focal_loss.py
class FocalLoss(keras.losses.Loss):
def init(self, gamma=2.0, alpha=0.25):
super().init()
self.gamma = gamma
self.alpha = alpha

text

#### 2. Data Augmentation
**Techniques:**
- Add Gaussian noise to landmarks (±0.01)
- Temporal jittering (shift ±2 frames)
- Horizontal flip (mirror x-coordinates)

Create: src/data/augmentation.py
def augment_landmarks(landmarks):
# Noise, jitter, flip implementations

text

#### 3. Architecture Improvements
- Add attention layer to LSTM
- Increase to 3 LSTM layers
- Try GRU instead of LSTM

#### 4. Retrain & Evaluate
- Compare with baseline (84%)
- Target: >88% overall, >30% on failed visemes

---

### **Phase 4: Inference Pipeline** (3-4 hours)

#### 1. Video Inference Script
Create: src/inference.py
def predict_video(video_path, model):
"""Extract landmarks and predict visemes"""
# 1. Extract landmarks with MediaPipe
# 2. Run model prediction
# 3. Return viseme sequence

text

#### 2. Viseme-to-Text Decoder
Create: src/decoder.py
def visemes_to_text(viseme_sequence):
"""Convert viseme predictions to readable text"""
# Use beam search or rule-based decoding

text

#### 3. Demo Application
Create: demo.py
- Load video or webcam
- Show predictions in real-time
- Display viseme sequence + text output
text

---

## 🎯 Success Metrics for Next Session

### Model Improvements:
- [ ] Viseme 1 (P/B/M): 0% → **>30%**
- [ ] Viseme 4 (T/D/N/L): 0% → **>30%**
- [ ] Viseme 13 (Closed vowels): 0% → **>20%**
- [ ] Overall accuracy: 84% → **>88%**

### Inference Pipeline:
- [ ] Can process arbitrary video files
- [ ] Outputs viseme sequence
- [ ] Converts visemes to approximate text
- [ ] Demo script works on webcam

---

## 📝 Code Snippets for Next Session

### Quick Start Commands:
Activate environment
source venv_lip2read/bin/activate

Inspect dataset
python src/data/inspect_data.py

Evaluate current model
python src/evaluate_model.py

Train new model (after improvements)
python src/train.py

text

### Test Single Video:
import sys
sys.path.append('src')
from data.extract_landmarks_grid_twostep import extract_from_video
from pathlib import Path

video = Path('data/raw/GRID/s1/video/mpg_6000/bbaf2n.mpg')
align = Path('data/raw/GRID/s1/align/bbaf2n.align')
landmarks, labels = extract_from_video(video, align)
print(f'Landmarks: {landmarks.shape}') # (75, 40, 3)

text

### Load Trained Model:
import tensorflow as tf
model = tf.keras.models.load_model('models/best_model.keras')
predictions = model.predict(X_test)

text

---

## 🚨 Known Issues & Limitations

1. **Class Imbalance:** 89% silence dominates predictions
2. **Visual Similarity:** P/B/M and T/D/N/L look identical visually
3. **Limited Vocabulary:** Only 31 GRID words covered
4. **Single Dataset:** Only GRID corpus (2000 videos)
5. **Landmark-Only:** No pixel-level visual features
6. **No Language Model:** Predictions are frame-independent

---

## 🔬 Research Context

**Baseline Performance:**
- Human lip-reading accuracy: ~40-60%
- State-of-art models (LipNet): ~95% on GRID
- Your model: **84% overall** (dominated by silence)

**What Makes This Hard:**
- Many phonemes look identical (homophones)
- Temporal context is crucial
- Real-world has occlusion, lighting, angles
- Limited training data compared to speech recognition

**Your Achievement:**
✅ Built working end-to-end pipeline  
✅ Solved critical technical blockers  
✅ Achieved reasonable baseline performance  
✅ Clear path to improvements

---

## 📚 Key Files to Reference

### Data Processing:
- `src/data/extract_landmarks_grid_twostep.py` - Video → Landmarks
- `src/utils/grid_word_to_viseme.py` - Word → Viseme mapping
- `src/data/inspect_data.py` - Dataset verification

### Model:
- `src/models/simple_frame_classifier.py` - Bi-LSTM architecture
- `src/train.py` - Training pipeline with sample weights
- `src/evaluate_model.py` - Per-class performance analysis

### Saved Models:
- `models/best_model.keras` - Use this for inference
- `models/final_model.keras` - Final epoch weights

---

## 🎓 Lessons Learned

1. **Always test with real data early** - Synthetic data worked, real GRID videos failed
2. **Debug systematically** - Two-step extraction discovered through scientific testing
3. **Class imbalance is critical** - Sample weights essential for imbalanced sequences
4. **Evaluation matters more than training accuracy** - Per-class metrics revealed true performance
5. **Environment management is crucial** - Python version issues cost 30+ minutes

---

## 🚀 Next Session Action Items

### Immediate (Session Start):
1. Activate `venv_lip2read`
2. Review this summary
3. Run `python src/evaluate_model.py` to refresh on current performance

### Option A (2-3 hours):
1. Implement Focal Loss (`src/utils/focal_loss.py`)
2. Add data augmentation (`src/data/augmentation.py`)
3. Retrain model with improvements
4. Evaluate and compare results

### Option B (3-4 hours):
1. Build inference script (`src/inference.py`)
2. Create viseme-to-text decoder (`src/decoder.py`)
3. Make demo application (`demo.py`)
4. Test on new videos

### Documentation:
1. Update `ROADMAP.md` with progress
2. Create `IMPROVEMENTS.md` to track experiments
3. Document inference API

---

## 🎯 Ultimate Goal

**Short-term:** Improve model to >88% overall, >30% on failed visemes  
**Medium-term:** Build working demo (video → text transcription)  
**Long-term:** Scale to larger datasets (LRW, LRS), better architecture (3D CNN + Transformer)

---

## ✅ Session Complete!

**What we built:**
- ✅ Complete data processing pipeline
- ✅ Working LSTM lip-reading model
- ✅ 84% accuracy on GRID corpus
- ✅ Clear evaluation and improvement path

**Time invested:** 2.5 hours  
**Lines of code:** ~800  
**Dataset size:** 71 MB (150K frames)  
**Model size:** 1.6 MB (421K parameters)

**Ready for:** Model improvements (Focal Loss, Augmentation) → Inference Pipeline → Production Demo

---

*End of Session Summary - December 15, 2025*
