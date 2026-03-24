# -*- coding: utf-8 -*-
"""
Tests for deepskin.imgproc module.
"""

import numpy as np
import pytest
import cv2

from deepskin.imgproc import imfill, get_perilesion_mask


class TestImfill:
    """Tests for imfill function."""
    
    def test_imfill_fills_holes(self):
        """Test that imfill correctly fills holes in a binary image."""
        # Create an image with a hole (white square with black center)
        img = np.zeros((20, 20), dtype=np.uint8)
        img[5:15, 5:15] = 255  # Outer white square
        img[8:12, 8:12] = 0    # Inner black hole
        
        result = imfill(img)
        
        # The hole should be filled
        assert result[10, 10] == 255
        # The outer boundary should remain
        assert result[5, 5] == 255
        assert result[14, 14] == 255
        
    def test_imfill_preserves_shape(self):
        """Test that imfill preserves input image shape."""
        img = np.ones((30, 40), dtype=np.uint8) * 255
        result = imfill(img)
        assert result.shape == (30, 40)
        
    def test_imfill_empty_image(self):
        """Test imfill with completely black image."""
        img = np.zeros((20, 20), dtype=np.uint8)
        result = imfill(img)
        # Should remain black (no holes to fill)
        assert np.all(result == 0)
        
    def test_imfill_full_image(self):
        """Test imfill with completely white image."""
        img = np.ones((20, 20), dtype=np.uint8) * 255
        result = imfill(img)
        # Should remain white
        assert np.all(result == 255)
        
    def test_imfill_multiple_holes(self):
        """Test imfill with multiple holes."""
        img = np.ones((30, 30), dtype=np.uint8) * 255
        # Create two holes
        img[5:8, 5:8] = 0
        img[20:23, 20:23] = 0
        
        result = imfill(img)
        
        # Both holes should be filled
        assert result[6, 6] == 255
        assert result[21, 21] == 255
        
    def test_imfill_returns_uint8(self):
        """Test that imfill returns uint8 array."""
        img = np.ones((20, 20), dtype=np.uint8) * 255
        result = imfill(img)
        assert result.dtype == np.uint8


class TestGetPerilesionMask:
    """Tests for get_perilesion_mask function."""
    
    def test_perilesion_mask_shape(self):
        """Test that perilesion mask has same shape as input."""
        mask = np.zeros((50, 60), dtype=np.uint8)
        mask[20:30, 20:30] = 255
        
        result = get_perilesion_mask(mask, ksize=(5, 5))
        
        assert result.shape == (50, 60)
        
    def test_perilesion_mask_returns_uint8(self):
        """Test that perilesion mask returns uint8 array."""
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[20:30, 20:30] = 255
        
        result = get_perilesion_mask(mask, ksize=(5, 5))
        
        assert result.dtype == np.uint8
        
    def test_perilesion_mask_non_empty(self):
        """Test that perilesion mask is created around wound area."""
        # Create a simple circular mask
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(mask, (32, 32), 10, 255, -1)
        
        result = get_perilesion_mask(mask, ksize=(10, 10))
        
        # The result should have some non-zero pixels
        assert np.any(result > 0)
        
    def test_perilesion_mask_ring_shape(self):
        """Test that perilesion mask forms a ring around the wound."""
        # Create a circular wound mask
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(mask, (32, 32), 15, 255, -1)
        
        result = get_perilesion_mask(mask, ksize=(10, 10))
        
        # Center should be empty (eroded)
        assert result[32, 32] == 0
        # There should be non-zero values in the ring area
        assert np.any(result > 0)
        
    def test_perilesion_mask_empty_input(self):
        """Test perilesion mask with empty input."""
        mask = np.zeros((50, 50), dtype=np.uint8)
        
        result = get_perilesion_mask(mask, ksize=(5, 5))
        
        # Result should also be empty
        assert np.all(result == 0)
        
    def test_perilesion_mask_different_ksizes(self):
        """Test perilesion mask with different kernel sizes."""
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(mask, (32, 32), 15, 255, -1)
        
        result_small = get_perilesion_mask(mask, ksize=(5, 5))
        result_large = get_perilesion_mask(mask, ksize=(20, 20))
        
        # Larger kernel should create wider perilesion area
        assert np.sum(result_large > 0) >= np.sum(result_small > 0)
        
    def test_perilesion_mask_full_input(self):
        """Test perilesion mask with completely filled input."""
        mask = np.ones((50, 50), dtype=np.uint8) * 255
        
        result = get_perilesion_mask(mask, ksize=(5, 5))
        
        # With full input, erosion reduces it and dilation stays same
        # Result should be the border area
        assert result.dtype == np.uint8
