import numpy as np
import h5py
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
import sys
import random

sys.path.append('src')
from models.simple_frame_classifier import create_model

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

def pad_sequence(seq, max_len):
    """Pad sequence to max_len."""
    if len(seq) >= max_len:
        return seq[:max_len]
    else:
        padding = np.zeros((max_len - len(seq),) + seq.shape[1:], dtype=seq.dtype)
        return np.concatenate([seq, padding], axis=0)

def compute_sample_weights(y, class_weights):
    """Compute sample weights for each timestep based on class weights"""
    sample_weights = np.zeros_like(y, dtype=np.float32)
    for i in range(len(y)):
        for j in range(len(y[i])):
            class_id = y[i][j]
            sample_weights[i][j] = class_weights.get(class_id, 1.0)
    return sample_weights

def load_dataset(hdf5_path, train_split=0.8, max_len=75):
    """Load and split the dataset with padding."""
    print(f"\n📂 Loading dataset from {hdf5_path}")
    
    all_landmarks = []
    all_labels = []
    
    with h5py.File(hdf5_path, 'r') as f:
        for video_id in f.keys():
            landmarks = f[video_id]['landmarks'][:]
            labels = f[video_id]['viseme_labels'][:]
            
            # Pad to max_len
            landmarks_padded = pad_sequence(landmarks, max_len)
            labels_padded = pad_sequence(labels, max_len)
            
            all_landmarks.append(landmarks_padded)
            all_labels.append(labels_padded)
    
    # Convert to numpy arrays
    all_landmarks = np.array(all_landmarks, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int32)
    
    print(f"✅ Loaded {len(all_landmarks)} videos")
    print(f"   Landmarks shape: {all_landmarks.shape}")
    print(f"   Labels shape: {all_labels.shape}")
    
    # Split into train/validation
    num_train = int(len(all_landmarks) * train_split)
    indices = np.random.permutation(len(all_landmarks))
    
    train_idx = indices[:num_train]
    val_idx = indices[num_train:]
    
    X_train = all_landmarks[train_idx]
    y_train = all_labels[train_idx]
    X_val = all_landmarks[val_idx]
    y_val = all_labels[val_idx]
    
    print(f"\n📊 Dataset split:")
    print(f"   Training: {len(X_train)} videos")
    print(f"   Validation: {len(X_val)} videos")
    
    return X_train, y_train, X_val, y_val

def main():
    print("\n" + "="*60)
    print("🎯 Lip2Read Training")
    print("="*60)
    
    # Load dataset
    dataset_path = "data/processed/landmarks_grid.h5"
    X_train, y_train, X_val, y_val = load_dataset(dataset_path)
    
    # Calculate class weights to handle imbalance
    print("\n📊 Calculating class weights...")
    y_train_flat = y_train.flatten()
    unique_classes, class_counts = np.unique(y_train_flat, return_counts=True)
    
    # Compute balanced class weights (inverse frequency)
    total_samples = len(y_train_flat)
    class_weights = {}
    for cls, count in zip(unique_classes, class_counts):
        weight = total_samples / (len(unique_classes) * count)
        class_weights[cls] = weight
    
    # Normalize weights to have mean of 1.0
    mean_weight = np.mean(list(class_weights.values()))
    class_weights = {k: v/mean_weight for k, v in class_weights.items()}
    
    print("Class weights:")
    for cls in sorted(class_weights.keys()):
        print(f"  Viseme {cls}: {class_weights[cls]:.2f}")
    
    # Compute sample weights for training and validation
    print("\n⚖️  Computing sample weights...")
    train_sample_weights = compute_sample_weights(y_train, class_weights)
    val_sample_weights = compute_sample_weights(y_val, class_weights)
    
    # Baseline configuration: standard loss, no augmentation
    # Create model
    print("\n🏗️  Building model...")
    model = create_model(
        input_shape=(X_train.shape[1], X_train.shape[2], X_train.shape[3]),
        num_classes=14
    )
    
    print("\n⚙️  Compiling model...")
    # Baseline configuration: standard loss, no augmentation
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'models/best_model.keras',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            verbose=1,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            verbose=1,
            min_lr=1e-6
        )
    ]
    
    # Train
    print("\n🚀 Starting training...")
    print(f"   Epochs: 20")
    print(f"   Batch size: 32")
    print(f"   Learning rate: 0.001")
    print(f"   Baseline configuration: standard loss, no augmentation")
    print("Using sample weights to handle class imbalance\n")
    
    history = model.fit(
        X_train, y_train,
        sample_weight=train_sample_weights,
        validation_data=(X_val, y_val, val_sample_weights),
        epochs=20,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    print("\n📊 Final Evaluation:")
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    
    print(f"   Training accuracy: {train_acc*100:.2f}%")
    print(f"   Validation accuracy: {val_acc*100:.2f}%")
    
    # Save final model
    model.save('models/final_model.keras')
    print("\n✅ Training complete!")
    print(f"   Best model saved to: models/best_model.keras")
    print(f"   Final model saved to: models/final_model.keras")

if __name__ == "__main__":
    main()
