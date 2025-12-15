import torch
from torch.utils.data import Dataset
import h5py
import numpy as np

class LandmarkDataset(Dataset):
    def __init__(self, h5_file_path, split='train', train_ratio=0.8):
        self.h5_file_path = h5_file_path
        
        # Load all video IDs
        with h5py.File(h5_file_path, 'r') as f:
            all_videos = list(f.keys())
        
        # Split into train/test
        np.random.seed(42)
        np.random.shuffle(all_videos)
        split_idx = int(len(all_videos) * train_ratio)
        
        if split == 'train':
            self.video_ids = all_videos[:split_idx]
        else:
            self.video_ids = all_videos[split_idx:]
        
        # Load all data into memory (small dataset)
        self.landmarks = []
        self.labels = []
        
        with h5py.File(h5_file_path, 'r') as f:
            for vid_id in self.video_ids:
                video = f[vid_id]
                lm = video['landmarks'][:]  # [T, 40, 3]
                labels = video['viseme_labels'][:]  # [T]
                
                # Flatten landmarks: [T, 40, 3] -> [T, 120]
                lm_flat = lm.reshape(len(lm), -1)
                
                self.landmarks.append(lm_flat)
                self.labels.append(labels)
        
        # Concatenate all videos
        self.landmarks = np.vstack(self.landmarks)
        self.labels = np.concatenate(self.labels)
        
        print(f"{split.upper()} set: {len(self.landmarks)} frames from {len(self.video_ids)} videos")
    
    def __len__(self):
        return len(self.landmarks)
    
    def __getitem__(self, idx):
        landmarks = torch.FloatTensor(self.landmarks[idx])
        label = torch.LongTensor([self.labels[idx]])[0]
        return landmarks, label

if __name__ == "__main__":
    # Test the dataset
    train_dataset = LandmarkDataset('data/processed/landmarks.h5', split='train')
    test_dataset = LandmarkDataset('data/processed/landmarks.h5', split='test')
    
    print(f"\n✅ Dataset created!")
    print(f"Sample: landmarks shape = {train_dataset[0][0].shape}, label = {train_dataset[0][1]}")
