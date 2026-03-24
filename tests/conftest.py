# -*- coding: utf-8 -*-
"""
Pytest configuration and shared fixtures for deepskin tests.
"""

import numpy as np
import pytest


@pytest.fixture
def sample_rgb_image():
    """Create a small sample RGB image for testing."""
    np.random.seed(42)
    return np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)


@pytest.fixture
def sample_grayscale_image():
    """Create a small sample grayscale image for testing."""
    np.random.seed(42)
    return np.random.randint(0, 256, size=(64, 64), dtype=np.uint8)


@pytest.fixture
def sample_binary_mask():
    """Create a sample binary mask with some non-zero region."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    # Create a central white square
    mask[20:44, 20:44] = 255
    return mask


@pytest.fixture
def sample_semantic_mask():
    """Create a sample 3-channel semantic mask (background, body, wound)."""
    h, w = 64, 64
    # Channel 0: background
    bg = np.ones((h, w), dtype=np.uint8) * 255
    # Channel 1: body
    body = np.zeros((h, w), dtype=np.uint8)
    body[10:54, 10:54] = 255
    bg[10:54, 10:54] = 0
    # Channel 2: wound
    wound = np.zeros((h, w), dtype=np.uint8)
    wound[25:40, 25:40] = 255
    body[25:40, 25:40] = 0
    
    return np.stack([bg, body, wound], axis=-1)


@pytest.fixture
def empty_mask():
    """Create an empty (all zeros) mask."""
    return np.zeros((64, 64), dtype=np.uint8)


@pytest.fixture
def small_mask():
    """Create a mask with very few non-zero pixels (less than 10)."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[30:33, 30:33] = 255
    return mask
