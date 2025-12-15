"""
Data augmentation functions for 3D facial landmark sequences.

This module provides augmentation techniques for lip-reading data with shape
(num_frames, 40, 3) where:
- num_frames = 75 (fixed sequence length)
- 40 = number of lip landmarks
- 3 = (x, y, z) coordinates
"""

import numpy as np
from typing import Tuple, Optional


def add_gaussian_noise(
    landmarks: np.ndarray,
    std: float = 0.01,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Add Gaussian noise to all coordinates in the landmark sequence.
    
    This augmentation helps the model become more robust to small variations
    in landmark detection accuracy and measurement noise.
    
    Parameters:
    -----------
    landmarks : np.ndarray
        Input landmark sequence with shape (num_frames, 40, 3).
        Expected shape: (75, 40, 3) for fixed-length sequences.
        
    std : float, default=0.01
        Standard deviation of the Gaussian noise to add.
        Small values (0.01-0.05) preserve the overall shape while adding
        realistic variation. Larger values may distort the lip shape.
        
    seed : int, optional
        Random seed for reproducibility. If None, uses current random state.
        
    Returns:
    --------
    np.ndarray
        Augmented landmarks with same shape as input (num_frames, 40, 3).
        Original landmarks with Gaussian noise added to all coordinates.
    
    Examples:
    --------
    >>> landmarks = np.random.randn(75, 40, 3)
    >>> noisy = add_gaussian_noise(landmarks, std=0.01, seed=42)
    >>> assert noisy.shape == landmarks.shape
    >>> assert not np.array_equal(noisy, landmarks)
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random
    
    # Generate noise with same shape as landmarks
    noise = rng.normal(loc=0.0, scale=std, size=landmarks.shape)
    
    # Add noise to all coordinates
    augmented = landmarks + noise
    
    return augmented


def temporal_jitter(
    landmarks: np.ndarray,
    max_shift: int = 2,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Randomly shift the sequence forward or backward in time.
    
    This augmentation simulates temporal misalignment and helps the model
    become more robust to slight timing variations in speech.
    
    Parameters:
    -----------
    landmarks : np.ndarray
        Input landmark sequence with shape (num_frames, 40, 3).
        Expected shape: (75, 40, 3) for fixed-length sequences.
        
    max_shift : int, default=2
        Maximum number of frames to shift forward or backward.
        Shift is randomly chosen from [-max_shift, max_shift].
        Small shifts (1-3 frames) preserve temporal coherence.
        
    seed : int, optional
        Random seed for reproducibility. If None, uses current random state.
        
    Returns:
    --------
    np.ndarray
        Augmented landmarks with same shape as input (num_frames, 40, 3).
        Sequence is shifted and padded with first/last frame to maintain length.
    
    Examples:
    --------
    >>> landmarks = np.random.randn(75, 40, 3)
    >>> jittered = temporal_jitter(landmarks, max_shift=2, seed=42)
    >>> assert jittered.shape == landmarks.shape
    >>> # First/last frames may be repeated for padding
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random
    
    num_frames = landmarks.shape[0]
    
    # Randomly choose shift direction and magnitude
    shift = rng.randint(-max_shift, max_shift + 1)
    
    if shift == 0:
        # No shift, return original
        return landmarks.copy()
    
    # Create output array
    augmented = np.zeros_like(landmarks)
    
    if shift > 0:
        # Shift forward: sequence starts later, pad beginning with first frame
        augmented[:shift] = landmarks[0]  # Pad with first frame
        augmented[shift:] = landmarks[:-shift]
    else:
        # Shift backward: sequence starts earlier, pad end with last frame
        shift = abs(shift)
        augmented[:num_frames-shift] = landmarks[shift:]
        augmented[num_frames-shift:] = landmarks[-1]  # Pad with last frame
    
    return augmented


def horizontal_flip(landmarks: np.ndarray) -> np.ndarray:
    """
    Mirror the x-coordinates horizontally while keeping y and z unchanged.
    
    This augmentation simulates different camera angles and helps the model
    learn symmetric lip movements. Useful for increasing dataset diversity.
    
    Parameters:
    -----------
    landmarks : np.ndarray
        Input landmark sequence with shape (num_frames, 40, 3).
        Expected shape: (75, 40, 3) for fixed-length sequences.
        Coordinates are (x, y, z) where x is horizontal position.
        
    Returns:
    --------
    np.ndarray
        Augmented landmarks with same shape as input (num_frames, 40, 3).
        X-coordinates are negated (flipped), y and z remain unchanged.
    
    Examples:
    --------
    >>> landmarks = np.random.randn(75, 40, 3)
    >>> flipped = horizontal_flip(landmarks)
    >>> assert flipped.shape == landmarks.shape
    >>> assert np.allclose(flipped[:, :, 0], -landmarks[:, :, 0])  # x flipped
    >>> assert np.allclose(flipped[:, :, 1], landmarks[:, :, 1])  # y same
    >>> assert np.allclose(flipped[:, :, 2], landmarks[:, :, 2])  # z same
    """
    # Create a copy to avoid modifying original
    augmented = landmarks.copy()
    
    # Flip x-coordinates (first dimension of coordinate vector)
    augmented[:, :, 0] = -augmented[:, :, 0]
    
    return augmented


def augment_batch(
    X: np.ndarray,
    y: np.ndarray,
    augmentation_factor: int = 2,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply random augmentations to a batch of landmark sequences.
    
    This function takes a batch of sequences and applies random augmentations
    to each sample, creating an augmented dataset that is larger by the
    augmentation_factor. Each sample has a 50% chance of receiving each
    augmentation type.
    
    Parameters:
    -----------
    X : np.ndarray
        Input batch of landmark sequences with shape (batch_size, 75, 40, 3).
        Each sample is a sequence of 75 frames with 40 landmarks and 3D coordinates.
        
    y : np.ndarray
        Input batch of labels with shape (batch_size, 75).
        Sequence labels corresponding to each frame in X.
        
    augmentation_factor : int, default=2
        Multiplier for dataset size. If 2, output will be 2x the input size.
        Each original sample generates (augmentation_factor - 1) augmented versions.
        
    seed : int, optional
        Random seed for reproducibility. If None, uses current random state.
        Note: Each sample gets its own random augmentation, so results may vary
        even with the same seed if batch order changes.
        
    Returns:
    --------
    Tuple[np.ndarray, np.ndarray]
        A tuple containing:
        - augmented_X: Augmented landmark sequences with shape
          (batch_size * augmentation_factor, 75, 40, 3)
        - augmented_y: Augmented labels with shape
          (batch_size * augmentation_factor, 75)
    
    Examples:
    --------
    >>> X = np.random.randn(32, 75, 40, 3)  # Batch of 32 sequences
    >>> y = np.random.randint(0, 14, (32, 75))  # 14 viseme classes
    >>> X_aug, y_aug = augment_batch(X, y, augmentation_factor=2, seed=42)
    >>> assert X_aug.shape == (64, 75, 40, 3)  # 2x original size
    >>> assert y_aug.shape == (64, 75)
    >>> # Original samples are preserved, augmented versions added
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random
    
    batch_size = X.shape[0]
    num_augmented = batch_size * (augmentation_factor - 1)
    
    # Initialize output arrays
    augmented_X = np.zeros((batch_size * augmentation_factor, *X.shape[1:]), dtype=X.dtype)
    augmented_y = np.zeros((batch_size * augmentation_factor, *y.shape[1:]), dtype=y.dtype)
    
    # Copy original samples
    augmented_X[:batch_size] = X
    augmented_y[:batch_size] = y
    
    # Generate augmented samples
    for i in range(num_augmented):
        # Select a random sample from the original batch
        orig_idx = rng.randint(0, batch_size)
        sample_X = X[orig_idx].copy()
        sample_y = y[orig_idx].copy()
        
        # Apply random augmentations (50% chance for each)
        # Use different seed for each augmentation to ensure variety
        aug_seed = rng.randint(0, 2**31) if seed is not None else None
        
        # Gaussian noise (50% chance)
        if rng.random() < 0.5:
            sample_X = add_gaussian_noise(sample_X, std=0.01, seed=aug_seed)
            if aug_seed is not None:
                aug_seed = rng.randint(0, 2**31)
        
        # Temporal jitter (50% chance)
        if rng.random() < 0.5:
            sample_X = temporal_jitter(sample_X, max_shift=2, seed=aug_seed)
            if aug_seed is not None:
                aug_seed = rng.randint(0, 2**31)
        
        # Horizontal flip (50% chance)
        if rng.random() < 0.5:
            sample_X = horizontal_flip(sample_X)
        
        # Store augmented sample
        augmented_X[batch_size + i] = sample_X
        augmented_y[batch_size + i] = sample_y
    
    return augmented_X, augmented_y
