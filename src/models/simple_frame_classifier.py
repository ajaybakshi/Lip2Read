import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def create_model(input_shape, num_classes=14):
    """
    Create a Bidirectional LSTM model for lip-reading.
    
    Args:
        input_shape: (seq_len, num_landmarks, num_coords) e.g., (75, 40, 3)
        num_classes: Number of viseme classes (default: 14)
    
    Returns:
        Compiled Keras model
    """
    
    model = keras.Sequential([
        # Input: (batch, seq_len, 40, 3)
        layers.Input(shape=input_shape),
        
        # Flatten landmarks per frame: (batch, seq_len, 120)
        layers.Reshape((input_shape[0], input_shape[1] * input_shape[2])),
        
        # Bidirectional LSTM
        layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
        
        # Dropout for regularization
        layers.Dropout(0.3),
        
        # Second LSTM layer
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.Dropout(0.3),
        
        # Dense layer for classification per frame
        layers.TimeDistributed(layers.Dense(num_classes, activation='softmax'))
    ])
    
    return model

def create_simple_model(input_shape, num_classes=14):
    """
    Simpler model for faster training (alternative).
    """
    
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Reshape((input_shape[0], input_shape[1] * input_shape[2])),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.Dropout(0.3),
        layers.TimeDistributed(layers.Dense(num_classes, activation='softmax'))
    ])
    
    return model


if __name__ == "__main__":
    # Test model creation
    model = create_model((75, 40, 3), num_classes=14)
    model.summary()
    
    print("\n✅ Model architecture created successfully!")
    print(f"   Input shape: (batch, 75, 40, 3)")
    print(f"   Output shape: (batch, 75, 14)")
    print(f"   Total parameters: {model.count_params():,}")
