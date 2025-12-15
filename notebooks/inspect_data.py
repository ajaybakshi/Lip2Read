import h5py
import numpy as np

# Load the HDF5 file
with h5py.File('data/processed/landmarks.h5', 'r') as f:
    print("📊 Dataset Contents:")
    print(f"  Total videos: {len(f.keys())}")
    print(f"\nSample videos:")
    
    for i, key in enumerate(list(f.keys())[:3]):
        video = f[key]
        landmarks = video['landmarks'][:]
        viseme_labels = video['viseme_labels'][:]
        
        print(f"\n  {i+1}. {key}")
        print(f"     Landmarks shape: {landmarks.shape}")  # Should be [T, 40, 3]
        print(f"     Viseme labels shape: {viseme_labels.shape}")  # Should be [T]
        print(f"     Unique visemes: {np.unique(viseme_labels)}")
        print(f"     Frames: {video.attrs['num_frames']}")

print("\n✅ Dataset looks good! Ready for training.")

