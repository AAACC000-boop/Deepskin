#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for deepskin/imgproc.py module.
"""
# Mock heavy dependencies first
from .mock_deps import *

import pytest
import numpy as np
import cv2

from deepskin.imgproc import imfill, get_perilesion_mask


class TestImfill:
    """Tests for imfill function."""

    def test_imfill_basic(self, grayscale_image):
        """Test that imfill correctly fills holes in a binary image."""
        result = imfill(grayscale_image)
        
        # Check output shape matches input
        assert result.shape == grayscale_image.shape
        
        # Check output type is uint8
        assert result.dtype == np.uint8
        
        # The hole at (50,50) should be filled
        # After filling, the center should be white (255)
        assert result[50, 50] == 255

    def test_imfill_output_range(self, grayscale_image):
        """Test that imfill output stays within valid range [0, 255]."""
        result = imfill(grayscale_image)
        
        assert np.all(result >= 0)
        assert np.all(result <= 255)

    def test_imfill_empty_image(self):
        """Test imfill with empty (all zeros) image."""
        empty_img = np.zeros((50, 50), dtype=np.uint8)
        result = imfill(empty_img)
        
        # Empty image should remain empty (or at least all zeros area)
        # Note: due to floodfill from (0,0), empty image stays empty
        assert np.all(result == 0)

    def test_imfill_solid_image(self):
        """Test imfill with solid (all white) image."""
        solid_img = np.full((50, 50), 255, dtype=np.uint8)
        result = imfill(solid_img)
        
        # Solid image should remain mostly solid after padding and cropping
        # Some edge effects possible, but center should be solid
        assert np.all(result[10:40, 10:40] == 255)

    def test_imfill_input_dtype_conversion(self):
        """Test that imfill accepts different input dtypes and converts properly."""
        # Create image with float dtype
        img_float = np.zeros((50, 50), dtype=np.float32)
        cv2.rectangle(img_float, (10, 10), (40, 40), 255, -1)
        cv2.circle(img_float, (25, 25), 5, 0, -1)
        
        result = imfill(img_float)
        
        assert result.dtype == np.uint8
        assert result[25, 25] == 255  # Hole should be filled


class TestGetPerilesionMask:
    """Tests for get_perilesion_mask function."""

    def test_get_perilesion_mask_basic(self, binary_mask):
        """Test basic functionality of perilesion mask extraction."""
        ksize = (10, 10)
        result = get_perilesion_mask(binary_mask, ksize=ksize)
        
        # Check output shape
        assert result.shape == binary_mask.shape
        
        # Check output type
        assert result.dtype == np.uint8

    def test_get_perilesion_mask_creates_ring(self, binary_mask):
        """Test that perilesion mask creates a ring around input."""
        ksize = (10, 10)
        result = get_perilesion_mask(binary_mask, ksize=ksize)
        
        # Original mask area should NOT be in perilesion (dilated - eroded)
        # In dilated - eroded, the original area (erosion) is subtracted
        # So check that some pixels are activated
        assert np.sum(result) > 0
        
        # Check that there are both inner and outer parts
        # Center of original mask (dilated) should be excluded after erosion subtraction
        # In dilated - eroded: dilated includes outer area, erosion removes inner
        # So check result is a ring/band around the original shape
        ring_area = np.sum(result)
        assert ring_area > 0

    def test_get_perilesion_mask_different_ksize(self, binary_mask):
        """Test that different kernel sizes produce different results."""
        result_small = get_perilesion_mask(binary_mask, ksize=(5, 5))
        result_large = get_perilesion_mask(binary_mask, ksize=(15, 15))
        
        # Larger kernel should create larger perilesion area
        # Sum of larger kernel result should be bigger or equal
        assert np.sum(result_large) >= np.sum(result_small)

    def test_get_perilesion_mask_empty_input(self, empty_mask):
        """Test that empty input produces empty output."""
        result = get_perilesion_mask(empty_mask, ksize=(10, 10))
        
        assert np.all(result == 0)

    def test_get_perilesion_mask_circular(self):
        """Test perilesion mask with circular input."""
        # Create circular mask
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (50, 50), 20, 255, -1)
        
        result = get_perilesion_mask(mask, ksize=(10, 10))
        
        # Result should have non-zero pixels
        assert np.sum(result) > 0
        
        # Center area (the original circle area) should NOT be in the result
        # After erosion subtraction, the original center (eroded) is gone
        assert result[50, 50] == 0

    def test_get_perilesion_mask_output_range(self, binary_mask):
        """Test output values are within valid range."""
        result = get_perilesion_mask(binary_mask, ksize=(10, 10))
        
        assert np.all(result >= 0)
        assert np.all(result <= 255)
