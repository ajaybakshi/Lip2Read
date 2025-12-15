# Lip2Read Project Roadmap

## Overview
Complete lip-reading AI system using MediaPipe + Bidirectional LSTM

---

## Phase 1: Data Preparation ✅ COMPLETE
- [x] Download GRID dataset (2000 videos)
- [x] Extract facial landmarks from videos (MediaPipe)
- [x] Solve MPG codec issue (two-step extraction)
- [x] Create word-to-viseme mapping
- [x] Create train/val/test splits (80/20)
- [x] Save to HDF5 format (71 MB)

**Status:** 100% Complete | **Duration:** 1 hour

---

## Phase 2: Model Development ✅ COMPLETE
- [x] Design Bi-LSTM architecture (421K params)
- [x] Implement training pipeline with sample weights
- [x] Set up evaluation metrics (per-class analysis)
- [x] Handle sequence padding (74-75 frames → 75)

**Status:** 100% Complete | **Duration:** 30 min

---

## Phase 3: Training & Evaluation ✅ 75% COMPLETE
- [x] Train initial model (20 epochs, early stopping)
- [x] Model evaluation and analysis
- [x] Per-viseme performance breakdown
- [ ] **Implement Focal Loss** ← NEXT SESSION
- [ ] **Add data augmentation**
- [ ] **Hyperparameter tuning**
- [ ] **Retrain and compare**

**Current Results:**
- Overall: 84.51% accuracy
- Best: Silence (92.6%), R-colored (89.7%)
- Failed: P/B/M (0%), T/D/N/L (0%), Closed vowels (0%)

**Status:** 75% Complete | **Next:** Model improvements

---

## Phase 4: Deployment 🔜 UPCOMING
- [ ] **Create inference pipeline** (video → predictions)
- [ ] **Build viseme-to-text decoder**
- [ ] **Demo application** (webcam/file input)
- [ ] Model optimization (quantization, pruning)
- [ ] Documentation and API

**Status:** Not Started | **Est. Duration:** 3-4 hours

---

## Phase 5: Future Improvements 💡 OPTIONAL
- [ ] 3D CNN architecture (process pixels, not landmarks)
- [ ] Transformer attention mechanism
- [ ] Expand to LRW dataset (1000 words)
- [ ] Expand to LRS2/LRS3 (sentences)
- [ ] Multi-speaker training
- [ ] Language model integration
- [ ] Real-time webcam processing

**Status:** Research Phase

---

## Timeline Summary

| Phase | Status | Duration | Completion |
|-------|--------|----------|------------|
| Phase 1 | ✅ | 1 hour | 100% |
| Phase 2 | ✅ | 30 min | 100% |
| Phase 3 | 🟡 | 1 hour | 75% |
| Phase 4 | ⏳ | TBD | 0% |
| Phase 5 | 💡 | TBD | 0% |

**Total Progress:** 68% Complete

---

## Next Session Goals

### Priority 1: Model Improvements (2-3 hours)
1. Implement Focal Loss
2. Add data augmentation
3. Retrain model
4. Target: >88% overall, >30% on failed visemes

### Priority 2: Inference Pipeline (3-4 hours)
1. Video inference script
2. Viseme-to-text decoder
3. Demo application

**Expected Outcome:** Working lip-reading demo with improved model

---

*Last Updated: December 15, 2025, 4:05 PM IST*
