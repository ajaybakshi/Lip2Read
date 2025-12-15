import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import sys
sys.path.append('src')

from models.single_frame_classifier import SingleFrameClassifier
from data.landmark_dataset import LandmarkDataset

def train():
    # Hyperparameters
    batch_size = 256
    learning_rate = 0.001
    num_epochs = 50
    device = torch.device('cpu')  # M2 Mac, use CPU for now
    
    # Create checkpoint directory
    Path('models/checkpoints').mkdir(parents=True, exist_ok=True)
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = LandmarkDataset('data/processed/landmarks.h5', split='train')
    test_dataset = LandmarkDataset('data/processed/landmarks.h5', split='test')
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    model = SingleFrameClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print(f"\n🚀 Starting training...")
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}\n")
    
    best_accuracy = 0.0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for landmarks, labels in train_loader:
            landmarks, labels = landmarks.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(landmarks)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Evaluation
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for landmarks, labels in test_loader:
                landmarks, labels = landmarks.to(device), labels.to(device)
                outputs = model(landmarks)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
        
        test_acc = 100. * test_correct / test_total
        
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Test Acc: {test_acc:.2f}%")
        
        # Save best model
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': test_acc,
            }, 'models/checkpoints/stage1_best.pth')
            print(f"  💾 Saved best model (accuracy: {test_acc:.2f}%)")
    
    print(f"\n✅ Training complete! Best test accuracy: {best_accuracy:.2f}%")

if __name__ == "__main__":
    train()
