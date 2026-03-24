#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared pytest fixtures and utilities for deepskin tests.
"""
import pytest
import numpy as np
import cv2


@pytest.fixture
def grayscale_image():
    """Create a simple grayscale test image (100x100)."""
    img = np.zeros((100, 100), dtype=np.uint8)
    # Draw a white square with a hole
    cv2.rectangle(img, (20, 20), (80, 80), 255, -1)
    cv2.circle(img, (50, 50), 15, 0, -1)
    return img


@pytest.fixture
def binary_mask():
    """Create a simple binary mask (100x100) with a solid square."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (30, 30), (70, 70), 255, -1)
    return mask


@pytest.fixture
def rgb_image():
    """Create a simple RGB test image (100x100x3)."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Colorful background
    img[:, :, 0] = 100  # R
    img[:, :, 1] = 50   # G
    img[:, :, 2] = 30   # B
    # Add a colored square
    img[30:70, 30:70, 0] = 200
    img[30:70, 30:70, 1] = 100
    img[30:70, 30:70, 2] = 50
    return img


@pytest.fixture
def semantic_mask():
    """Create a semantic segmentation mask (100x100x3).
    
    Channels: [wound, body, background]
    """
    mask = np.zeros((100, 100, 3), dtype=np.uint8)
    # Background (channel 2)
    mask[:, :, 2] = 255
    # Body area (channel 1)
    mask[10:90, 10:90, 1] = 255
    mask[10:90, 10:90, 2] = 0
    # Wound area (channel 0)
    mask[30:70, 30:70, 0] = 255
    mask[30:70, 30:70, 1] = 0
    return mask


@pytest.fixture
def empty_mask():
    """Create an empty (all zeros) mask."""
    return np.zeros((100, 100), dtype=np.uint8)


def create_test_image(shape=(100, 100, 3), dtype=np.uint8, fill_value=None):
    """Create a test image with optional fill value."""
    if fill_value is not None:
        return np.full(shape, fill_value, dtype=dtype)
    return np.zeros(shape, dtype=dtype)


def create_circle_mask(shape=(100, 100), center=(50, 50), radius=20):
    """Create a circular binary mask."""
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    return mask
