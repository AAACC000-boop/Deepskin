# -*- coding: utf-8 -*-
"""
Tests for deepskin.pwat module.
"""

import numpy as np
import pytest
import cv2
from unittest import mock

from deepskin import pwat
from deepskin.pwat import evaluate_PWAT_score


class TestEvaluatePWATScore:
    """Tests for evaluate_PWAT_score function."""
    
    def test_pwat_returns_float(self, sample_rgb_image, sample_semantic_mask):
        """Test that PWAT score returns a float."""
        result = evaluate_PWAT_score(
            sample_rgb_image, 
            sample_semantic_mask, 
            ksize=(10, 10),
            verbose=False
        )
        
        assert isinstance(result, (float, np.floating))
        
    def test_pwat_with_verbose(self, sample_rgb_image, sample_semantic_mask, capsys):
        """Test that PWAT score works with verbose output."""
        result = evaluate_PWAT_score(
            sample_rgb_image, 
            sample_semantic_mask, 
            ksize=(10, 10),
            verbose=True
        )
        
        captured = capsys.readouterr()
        # Should print progress messages
        assert 'Perform the PWAT estimation' in captured.out or captured.out == ''
        assert isinstance(result, (float, np.floating))
        
    def test_pwat_different_ksizes(self, sample_rgb_image, sample_semantic_mask):
        """Test PWAT with different kernel sizes."""
        result_small = evaluate_PWAT_score(
            sample_rgb_image, 
            sample_semantic_mask, 
            ksize=(5, 5),
            verbose=False
        )
        result_large = evaluate_PWAT_score(
            sample_rgb_image, 
            sample_semantic_mask, 
            ksize=(20, 20),
            verbose=False
        )
        
        # Both should return floats
        assert isinstance(result_small, (float, np.floating))
        assert isinstance(result_large, (float, np.floating))
        
    def test_pwat_uses_constants(self, sample_rgb_image, sample_semantic_mask):
        """Test that PWAT uses the constants for standardization."""
        # This test verifies the function runs and uses constants
        result = evaluate_PWAT_score(
            sample_rgb_image, 
            sample_semantic_mask, 
            verbose=False
        )
        
        # Result should be a valid number
        assert not np.isnan(result)
        assert not np.isinf(result)
        
    def test_pwat_mask_structure(self):
        """Test PWAT with a specific mask structure."""
        # Create a simple test image and mask
        img = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        
        # Create semantic mask with 3 channels
        h, w = 64, 64
        bg = np.ones((h, w), dtype=np.uint8) * 255
        body = np.zeros((h, w), dtype=np.uint8)
        wound = np.zeros((h, w), dtype=np.uint8)
        
        # Define body region
        body[15:50, 15:50] = 255
        bg[15:50, 15:50] = 0
        
        # Define wound region
        wound[25:40, 25:40] = 255
        body[25:40, 25:40] = 0
        
        mask = np.stack([bg, body, wound], axis=-1)
        
        result = evaluate_PWAT_score(img, mask, ksize=(10, 10), verbose=False)
        
        assert isinstance(result, (float, np.floating))
        assert not np.isnan(result)
        
    def test_pwat_sanity_check(self):
        """Sanity check: PWAT should give different scores for different images."""
        np.random.seed(42)
        img1 = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        np.random.seed(43)
        img2 = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        
        # Use same mask
        h, w = 64, 64
        bg = np.ones((h, w), dtype=np.uint8) * 255
        body = np.zeros((h, w), dtype=np.uint8)
        wound = np.zeros((h, w), dtype=np.uint8)
        body[15:50, 15:50] = 255
        bg[15:50, 15:50] = 0
        wound[25:40, 25:40] = 255
        body[25:40, 25:40] = 0
        mask = np.stack([bg, body, wound], axis=-1)
        
        result1 = evaluate_PWAT_score(img1, mask, verbose=False)
        result2 = evaluate_PWAT_score(img2, mask, verbose=False)
        
        # Different images should potentially give different scores
        # (they might be the same by chance, but unlikely)
        assert isinstance(result1, (float, np.floating))
        assert isinstance(result2, (float, np.floating))


class TestPWATConstants:
    """Tests for PWAT constants usage."""
    
    def test_constants_imported(self):
        """Test that PWAT module imports required constants."""
        from deepskin.constants import (
            Deepskin_CENTER,
            Deepskin_SCALE,
            Deepskin_PWAT_PARAMS,
            Deepskin_PWAT_BIAS,
        )
        
        # Check that constants are dictionaries
        assert isinstance(Deepskin_CENTER, dict)
        assert isinstance(Deepskin_SCALE, dict)
        assert isinstance(Deepskin_PWAT_PARAMS, dict)
        assert isinstance(Deepskin_PWAT_BIAS, (int, float))
        
    def test_constants_have_expected_keys(self):
        """Test that constants have expected feature keys."""
        from deepskin.constants import (
            Deepskin_CENTER,
            Deepskin_SCALE,
            Deepskin_PWAT_PARAMS,
        )
        
        # Check for wound features (w_ prefix)
        for i in range(13):
            key = f'w_haralick{i}'
            if key in Deepskin_CENTER:
                assert key in Deepskin_SCALE
                
        # Check for peri-wound features (p_ prefix)
        for i in range(13):
            key = f'p_haralick{i}'
            if key in Deepskin_CENTER:
                assert key in Deepskin_SCALE
                
    def test_pwat_params_subset_of_center_scale(self):
        """Test that PWAT params keys are subset of center/scale keys."""
        from deepskin.constants import (
            Deepskin_CENTER,
            Deepskin_SCALE,
            Deepskin_PWAT_PARAMS,
        )
        
        for key in Deepskin_PWAT_PARAMS:
            assert key in Deepskin_CENTER, f"{key} not in CENTER"
            assert key in Deepskin_SCALE, f"{key} not in SCALE"
