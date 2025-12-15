import torch
import torch.nn as nn
import torch.nn.functional as F

class SingleFrameClassifier(nn.Module):
    def __init__(self, input_size=120, hidden_size_1=256, hidden_size_2=128, num_classes=12):
        super(SingleFrameClassifier, self).__init__()
        
        self.fc1 = nn.Linear(input_size, hidden_size_1)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(hidden_size_1, hidden_size_2)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(hidden_size_2, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # x shape: [batch, 120]
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        
        x = self.fc3(x)  # Raw logits
        return x
    
    def get_probabilities(self, x):
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)
    
    def get_confidence(self, x):
        probs = self.get_probabilities(x)
        return torch.max(probs, dim=-1)[0]

if __name__ == "__main__":
    # Test the model
    model = SingleFrameClassifier()
    dummy_input = torch.randn(16, 120)  # Batch of 16
    output = model(dummy_input)
    print(f"Model created successfully!")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"✅ Model test passed!")

