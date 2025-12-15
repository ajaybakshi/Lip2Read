import h5py
import numpy as np
from pathlib import Path

def inspect_dataset(hdf5_path):
    """Inspect the GRID landmarks dataset."""
    
    print(f"\n🔍 Inspecting: {hdf5_path}\n")
    
    with h5py.File(hdf5_path, 'r') as f:
        num_videos = len(f.keys())
        print(f"📊 Total videos: {num_videos}")
        
        # Collect statistics
        total_frames = 0
        all_visemes = []
        video_lengths = []
        
        for video_id in f.keys():
            grp = f[video_id]
            num_frames = grp['landmarks'].shape[0]
            total_frames += num_frames
            video_lengths.append(num_frames)
            
            viseme_labels = grp['viseme_labels'][:]
            all_visemes.extend(viseme_labels)
        
        print(f"📹 Total frames: {total_frames:,}")
        print(f"⏱️  Average frames per video: {np.mean(video_lengths):.1f}")
        print(f"📏 Min/Max frames: {min(video_lengths)}/{max(video_lengths)}")
        
        # Viseme distribution
        unique_visemes, counts = np.unique(all_visemes, return_counts=True)
        print(f"\n🎯 Viseme Distribution (14 classes):")
        print(f"{'Viseme':<10} {'Count':<12} {'Percentage':<10}")
        print("-" * 35)
        for vis, count in zip(unique_visemes, counts):
            pct = (count / len(all_visemes)) * 100
            print(f"{vis:<10} {count:<12,} {pct:>6.2f}%")
        
        # Sample video details
        print(f"\n📋 Sample Video Details:")
        sample_id = list(f.keys())[0]
        sample_grp = f[sample_id]
        print(f"  Video ID: {sample_id}")
        print(f"  Landmarks shape: {sample_grp['landmarks'].shape}")
        print(f"  Viseme labels shape: {sample_grp['viseme_labels'].shape}")
        print(f"  Viseme labels: {sample_grp['viseme_labels'][:20]}...")
        
        # File size
        file_size = Path(hdf5_path).stat().st_size / (1024 * 1024)
        print(f"\n💾 File size: {file_size:.2f} MB")
        
    print("\n✅ Dataset inspection complete!\n")

if __name__ == "__main__":
    dataset_path = "data/processed/landmarks_grid.h5"
    inspect_dataset(dataset_path)
EOF
