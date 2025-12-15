"""
Focal Loss implementation for handling severe class imbalance in sequence classification.

Focal Loss addresses class imbalance by down-weighting easy examples and focusing
training on hard examples. This implementation is compatible with 3D tensors
(batch, timesteps, classes) and TimeDistributed layers.
"""

import tensorflow as tf
from tensorflow import keras
import keras


@keras.saving.register_keras_serializable(package="CustomLosses")
class SparseCategoricalFocalCrossentropy(keras.losses.Loss):
    """
    Sparse Categorical Focal Crossentropy loss for handling class imbalance.
    
    Focal Loss is designed to address the class imbalance problem by focusing
    learning on hard examples. It applies a modulating factor to the standard
    cross-entropy loss, reducing the relative loss for well-classified examples
    and putting more focus on hard, misclassified examples.
    
    Formula: FL = -alpha * (1 - p_t)^gamma * log(p_t)
    where p_t is the predicted probability for the true class.
    
    Parameters:
    -----------
    gamma : float, default=2.0
        Focusing parameter. Higher values increase the focus on hard examples.
        When gamma=0, focal loss reduces to standard cross-entropy.
        Typical values range from 0.5 to 5.0.
        
    alpha : float, default=0.25
        Balancing factor for rare class. Can be a float or a list/tensor of
        floats for class-specific weights. When alpha=1, no class weighting
        is applied. Lower values down-weight the contribution of common classes.
        
    from_logits : bool, default=False
        Whether the predictions are logits (raw, unnormalized scores) or
        probabilities. If True, softmax will be applied to predictions.
        
    name : str, default='sparse_categorical_focal_crossentropy'
        Name for the loss function.
    
    Attributes:
    -----------
    gamma : float
        Focusing parameter for hard examples.
        
    alpha : float
        Balancing factor for class weights.
        
    from_logits : bool
        Whether predictions are logits or probabilities.
    
    Examples:
    --------
    >>> # For sequence classification with TimeDistributed layers
    >>> model = keras.Sequential([
    ...     keras.layers.TimeDistributed(keras.layers.Dense(10)),
    ... ])
    >>> model.compile(
    ...     optimizer='adam',
    ...     loss=SparseCategoricalFocalCrossentropy(gamma=2.0, alpha=0.25)
    ... )
    >>> # y_true shape: (batch, timesteps)
    >>> # y_pred shape: (batch, timesteps, num_classes)
    """
    
    def __init__(
        self,
        gamma=2.0,
        alpha=0.25,
        from_logits=False,
        name='sparse_categorical_focal_crossentropy',
        **kwargs
    ):
        super().__init__(name=name, **kwargs)
        self.gamma = gamma
        self.alpha = alpha
        self.from_logits = from_logits
    
    def call(self, y_true, y_pred):
        """
        Compute focal loss.
        
        Parameters:
        -----------
        y_true : tf.Tensor
            True labels. Shape: (batch_size,) or (batch_size, timesteps)
            for sequence classification. Must be integer class indices.
            
        y_pred : tf.Tensor
            Predicted probabilities or logits. Shape: (batch_size, num_classes)
            or (batch_size, timesteps, num_classes) for sequence classification.
        
        Returns:
        --------
        tf.Tensor
            Focal loss value. Shape matches y_true (scalar if reduction='sum_over_batch_size').
        """
        # Ensure y_pred is probabilities if not from logits
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred, axis=-1)
        
        # Store original shape for reshaping later
        original_shape = tf.shape(y_pred)
        
        # Flatten for processing: handle both 2D and 3D tensors
        # For 3D: (batch, timesteps, classes) -> (batch * timesteps, classes)
        # For 2D: (batch, classes) -> (batch, classes) [no change]
        y_pred_shape = tf.shape(y_pred)
        
        # Get number of classes (last dimension)
        num_classes = y_pred_shape[-1]
        
        # Reshape to 2D: (..., num_classes) -> (-1, num_classes)
        y_pred_flat = tf.reshape(y_pred, [-1, num_classes])
        y_true_flat = tf.reshape(y_true, [-1])
        
        # Get the predicted probability for the true class
        # Convert sparse labels to one-hot for indexing
        y_true_one_hot = tf.one_hot(
            tf.cast(y_true_flat, tf.int32),
            depth=tf.shape(y_pred_flat)[-1]
        )
        y_true_one_hot = tf.cast(y_true_one_hot, y_pred_flat.dtype)
        
        # Extract probability of true class: p_t
        p_t = tf.reduce_sum(y_pred_flat * y_true_one_hot, axis=-1)
        
        # Compute modulating factor: (1 - p_t)^gamma
        modulating_factor = tf.pow(1.0 - p_t, self.gamma)
        
        # Compute alpha weighting
        if isinstance(self.alpha, (list, tuple)) or tf.is_tensor(self.alpha):
            # Class-specific alpha weights
            alpha_t = tf.gather(self.alpha, tf.cast(y_true_flat, tf.int32))
            alpha_t = tf.cast(alpha_t, y_pred_flat.dtype)
        else:
            # Single alpha value
            alpha_t = tf.constant(self.alpha, dtype=y_pred_flat.dtype)
        
        # Compute cross-entropy: -log(p_t)
        # Add small epsilon to avoid log(0)
        epsilon = tf.keras.backend.epsilon()
        p_t = tf.clip_by_value(p_t, epsilon, 1.0 - epsilon)
        cross_entropy = -tf.math.log(p_t)
        
        # Compute focal loss: -alpha * (1 - p_t)^gamma * log(p_t)
        focal_loss = alpha_t * modulating_factor * cross_entropy
        
        # Reshape back to original shape (excluding the last dimension)
        # For 3D input (batch, timesteps, classes): output (batch, timesteps)
        # For 2D input (batch, classes): output (batch,)
        focal_loss = tf.reshape(focal_loss, original_shape[:-1])
        
        return focal_loss
    
    def get_config(self):
        """Return the configuration of the loss function."""
        config = super().get_config()
        config.update({
            'gamma': self.gamma,
            'alpha': self.alpha,
            'from_logits': self.from_logits,
        })
        return config
