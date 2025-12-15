import numpy as np
import h5py
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
import sys

sys.path.append('src')
from utils.focal_loss import SparseCategoricalFocalCrossentropy

def load_test_data(hdf5_path, max_len=75):
    """Load a subset for testing."""
    X, y = [], []
    
    with h5py.File(hdf5_path, 'r') as f:
        # Take last 200 videos as test set
        video_ids = list(f.keys())[-200:]
        
        for video_id in video_ids:
            landmarks = f[video_id]['landmarks'][:]
            labels = f[video_id]['viseme_labels'][:]
            
            # Pad if needed
            if len(landmarks) < max_len:
                pad_len = max_len - len(landmarks)
                landmarks = np.pad(landmarks, ((0, pad_len), (0, 0), (0, 0)))
                labels = np.pad(labels, (0, pad_len))
            
            X.append(landmarks[:max_len])
            y.append(labels[:max_len])
    
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def main():
    print("\n" + "="*60)
    print("🔍 Lip2Read Model Evaluation")
    print("="*60)
    
    # Load test data
    print("\n📂 Loading test data...")
    X_test, y_test = load_test_data("data/processed/landmarks_grid.h5")
    print(f"✅ Loaded {len(X_test)} test videos")
    
    # Load best model
    print("\n🤖 Loading best model...")
    model = keras.models.load_model(
        'models/best_model.keras',
        custom_objects={'SparseCategoricalFocalCrossentropy': SparseCategoricalFocalCrossentropy}
    )
    
    # Predict
    print("\n🔮 Making predictions...")
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=-1)
    
    # Flatten for metrics
    y_test_flat = y_test.flatten()
    y_pred_flat = y_pred_classes.flatten()
    
    # Overall accuracy
    overall_acc = np.mean(y_test_flat == y_pred_flat)
    print(f"\n📊 Overall Accuracy: {overall_acc*100:.2f}%")
    
    # Per-class metrics
    print("\n📈 Per-Class Performance:")
    print("="*60)
    
    viseme_names = {
        0: "Silence",
        1: "P, B, M (lips together)",
        2: "F, V (lips-teeth)",
        4: "T, D, N, L (tongue-alveolar)",
        5: "K, G (back of tongue)",
        6: "S, Z (hissing)",
        8: "W (lip rounding)",
        9: "R (r-colored)",
        11: "AH, AA, AO (open vowels)",
        12: "EH, AE, UH (mid vowels)",
        13: "IH, IY, UW (closed vowels)"
    }
    
    for viseme_id in sorted(np.unique(y_test_flat)):
        mask = y_test_flat == viseme_id
        if mask.sum() > 0:
            acc = np.mean(y_pred_flat[mask] == viseme_id)
            count = mask.sum()
            name = viseme_names.get(viseme_id, f"Unknown {viseme_id}")
            print(f"Viseme {viseme_id:2d} ({name:30s}): {acc*100:5.2f}% ({count:6d} frames)")
    
    # Confusion matrix for non-silence classes
    print("\n🔢 Confusion Matrix (excluding silence):")
    non_silence_mask = y_test_flat != 0
    if non_silence_mask.sum() > 0:
        cm = confusion_matrix(
            y_test_flat[non_silence_mask], 
            y_pred_flat[non_silence_mask]
        )
        print(cm)
    
    print("\n✅ Evaluation complete!")

if __name__ == "__main__":
    main()
