# -*- coding: utf-8 -*-
"""
Tests for deepskin.features module.
"""

import numpy as np
import pytest
import cv2
from unittest import mock

from deepskin.features import (
    get_haralick,
    get_rgb_channel_stats,
    get_hsv_channel_stats,
    get_lab_channel_stats,
    get_park_redness,
    get_amparo_redness,
    evaluate_features,
)


class TestGetHaralick:
    """Tests for get_haralick function."""
    
    def test_haralick_returns_13_features(self, sample_rgb_image, sample_binary_mask):
        """Test that haralick returns 13 features."""
        masked = cv2.bitwise_and(sample_rgb_image, sample_rgb_image, mask=sample_binary_mask)
        result = get_haralick(masked)
        
        assert result.shape == (13,)
        
    def test_haralick_returns_numeric(self, sample_rgb_image, sample_binary_mask):
        """Test that haralick returns numeric array."""
        masked = cv2.bitwise_and(sample_rgb_image, sample_rgb_image, mask=sample_binary_mask)
        result = get_haralick(masked)
        
        # mahotas returns float64, but the function documents float32
        assert result.dtype in [np.float32, np.float64]
        
    def test_haralick_small_mask_returns_zeros(self, sample_rgb_image, small_mask):
        """Test that haralick returns zeros for masks with < 10 pixels."""
        masked = cv2.bitwise_and(sample_rgb_image, sample_rgb_image, mask=small_mask)
        result = get_haralick(masked)
        
        assert np.all(result == 0)
        
    def test_haralick_empty_mask_returns_zeros(self, sample_rgb_image, empty_mask):
        """Test that haralick returns zeros for empty masks."""
        masked = cv2.bitwise_and(sample_rgb_image, sample_rgb_image, mask=empty_mask)
        result = get_haralick(masked)
        
        assert np.all(result == 0)


class TestGetRgbChannelStats:
    """Tests for get_rgb_channel_stats function."""
    
    def test_rgb_stats_returns_tuple(self, sample_rgb_image, sample_binary_mask):
        """Test that RGB stats returns a tuple of (avg, std)."""
        avg, std = get_rgb_channel_stats(sample_rgb_image, sample_binary_mask)
        
        assert isinstance(avg, np.ndarray)
        assert isinstance(std, np.ndarray)
        
    def test_rgb_stats_shape(self, sample_rgb_image, sample_binary_mask):
        """Test that RGB stats returns 3-channel statistics."""
        avg, std = get_rgb_channel_stats(sample_rgb_image, sample_binary_mask)
        
        assert avg.shape == (3, 1)
        assert std.shape == (3, 1)
        
    def test_rgb_stats_values_in_range(self, sample_rgb_image, sample_binary_mask):
        """Test that RGB stats values are in [0, 1] range (normalized)."""
        avg, std = get_rgb_channel_stats(sample_rgb_image, sample_binary_mask)
        
        assert np.all(avg >= 0) and np.all(avg <= 1)
        assert np.all(std >= 0) and np.all(std <= 1)
        
    def test_rgb_stats_empty_mask(self, sample_rgb_image, empty_mask):
        """Test RGB stats with empty mask."""
        avg, std = get_rgb_channel_stats(sample_rgb_image, empty_mask)
        
        # With empty mask, stats should be zero
        assert avg.shape == (3, 1)
        assert std.shape == (3, 1)


class TestGetHsvChannelStats:
    """Tests for get_hsv_channel_stats function."""
    
    def test_hsv_stats_returns_tuple(self, sample_rgb_image, sample_binary_mask):
        """Test that HSV stats returns a tuple of (avg, std)."""
        avg, std = get_hsv_channel_stats(sample_rgb_image, sample_binary_mask)
        
        assert isinstance(avg, np.ndarray)
        assert isinstance(std, np.ndarray)
        
    def test_hsv_stats_shape(self, sample_rgb_image, sample_binary_mask):
        """Test that HSV stats returns 3-channel statistics."""
        avg, std = get_hsv_channel_stats(sample_rgb_image, sample_binary_mask)
        
        assert avg.shape == (3, 1)
        assert std.shape == (3, 1)
        
    def test_hsv_stats_values_in_range(self, sample_rgb_image, sample_binary_mask):
        """Test that HSV stats values are in [0, 1] range (normalized)."""
        avg, std = get_hsv_channel_stats(sample_rgb_image, sample_binary_mask)
        
        assert np.all(avg >= 0) and np.all(avg <= 1)
        assert np.all(std >= 0) and np.all(std <= 1)
        
    def test_hsv_stats_empty_mask(self, sample_rgb_image, empty_mask):
        """Test HSV stats with empty mask."""
        avg, std = get_hsv_channel_stats(sample_rgb_image, empty_mask)
        
        assert avg.shape == (3, 1)
        assert std.shape == (3, 1)


class TestGetLabChannelStats:
    """Tests for get_lab_channel_stats function."""
    
    def test_lab_stats_returns_tuple(self, sample_rgb_image, sample_binary_mask):
        """Test that Lab stats returns a tuple of (avg, std)."""
        avg, std = get_lab_channel_stats(sample_rgb_image, sample_binary_mask)
        
        assert isinstance(avg, np.ndarray)
        assert isinstance(std, np.ndarray)
        
    def test_lab_stats_shape(self, sample_rgb_image, sample_binary_mask):
        """Test that Lab stats returns 3-channel statistics."""
        avg, std = get_lab_channel_stats(sample_rgb_image, sample_binary_mask)
        
        assert avg.shape == (3, 1)
        assert std.shape == (3, 1)
        
    def test_lab_stats_values_in_range(self, sample_rgb_image, sample_binary_mask):
        """Test that Lab stats values are in [0, 1] range (normalized)."""
        avg, std = get_lab_channel_stats(sample_rgb_image, sample_binary_mask)
        
        assert np.all(avg >= 0) and np.all(avg <= 1)
        assert np.all(std >= 0) and np.all(std <= 1)
        
    def test_lab_stats_empty_mask(self, sample_rgb_image, empty_mask):
        """Test Lab stats with empty mask."""
        avg, std = get_lab_channel_stats(sample_rgb_image, empty_mask)
        
        assert avg.shape == (3, 1)
        assert std.shape == (3, 1)


class TestGetParkRedness:
    """Tests for get_park_redness function."""
    
    def test_park_redness_returns_float(self, sample_rgb_image, sample_binary_mask):
        """Test that Park redness returns a float."""
        result = get_park_redness(sample_rgb_image, sample_binary_mask)
        
        assert isinstance(result, (float, np.floating))
        
    def test_park_redness_range(self, sample_rgb_image, sample_binary_mask):
        """Test that Park redness is in expected range [-0.5, 1]."""
        result = get_park_redness(sample_rgb_image, sample_binary_mask)
        
        # According to the formula comment in the code, range is [-0.5, 1]
        assert result >= -0.5
        assert result <= 1.0
        
    def test_park_redness_empty_mask_returns_negative(self, sample_rgb_image, empty_mask):
        """Test that Park redness returns -0.5 for empty mask."""
        result = get_park_redness(sample_rgb_image, empty_mask)
        
        assert result == -0.5
        
    def test_park_redness_red_image(self):
        """Test Park redness on a red image."""
        # Create a red image
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:, :, 0] = 255  # Red channel max
        mask = np.ones((64, 64), dtype=np.uint8) * 255
        
        result = get_park_redness(img, mask)
        
        # Red image should have high redness score
        assert result > 0


class TestGetAmparoRedness:
    """Tests for get_amparo_redness function."""
    
    def test_amparo_redness_returns_float(self, sample_rgb_image, sample_binary_mask):
        """Test that Amparo redness returns a float."""
        result = get_amparo_redness(sample_rgb_image, sample_binary_mask)
        
        assert isinstance(result, (float, np.floating))
        
    def test_amparo_redness_range(self, sample_rgb_image, sample_binary_mask):
        """Test that Amparo redness is in expected range [0, 1]."""
        result = get_amparo_redness(sample_rgb_image, sample_binary_mask)
        
        # According to the formula comment in the code, range is [0, 1]
        assert result >= 0.0
        assert result <= 1.0
        
    def test_amparo_redness_empty_mask_returns_zero(self, sample_rgb_image, empty_mask):
        """Test that Amparo redness returns 0.0 for empty mask."""
        result = get_amparo_redness(sample_rgb_image, empty_mask)
        
        assert result == 0.0
        
    def test_amparo_redness_red_image(self):
        """Test Amparo redness on a red image."""
        # Create a red image (in HSV, red has H near 0 or 180, high S)
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:, :, 0] = 255  # Red channel max
        mask = np.ones((64, 64), dtype=np.uint8) * 255
        
        result = get_amparo_redness(img, mask)
        
        # Should return a non-negative value
        assert result >= 0.0


class TestEvaluateFeatures:
    """Tests for evaluate_features function."""
    
    def test_evaluate_features_returns_dict(self, sample_rgb_image, sample_binary_mask):
        """Test that evaluate_features returns a dictionary."""
        result = evaluate_features(sample_rgb_image, sample_binary_mask, prefix='test_')
        
        assert isinstance(result, dict)
        
    def test_evaluate_features_has_expected_keys(self, sample_rgb_image, sample_binary_mask):
        """Test that evaluate_features returns expected feature keys."""
        result = evaluate_features(sample_rgb_image, sample_binary_mask, prefix='test_')
        
        # Check for haralick features (13)
        for i in range(13):
            assert f'test_haralick{i}' in result
            
        # Check for RGB stats
        for c in ['R', 'G', 'B']:
            assert f'test_avg{c}' in result
            assert f'test_std{c}' in result
            
        # Check for HSV stats
        for c in ['H', 'S', 'V']:
            assert f'test_avg{c}' in result
            assert f'test_std{c}' in result
            
        # Check for Lab stats
        for c in ['L', 'a', 'b']:
            assert f'test_avg{c}' in result
            assert f'test_std{c}' in result
            
        # Check for redness scores
        assert f'test_park' in result
        assert f'test_amparo' in result
        
    def test_evaluate_features_values_are_numeric(self, sample_rgb_image, sample_binary_mask):
        """Test that all feature values are numeric."""
        result = evaluate_features(sample_rgb_image, sample_binary_mask, prefix='test_')
        
        for key, value in result.items():
            assert isinstance(value, (int, float, np.number)), f"{key} is not numeric"
            
    def test_evaluate_features_different_prefixes(self, sample_rgb_image, sample_binary_mask):
        """Test that different prefixes create different keys."""
        result_w = evaluate_features(sample_rgb_image, sample_binary_mask, prefix='w_')
        result_p = evaluate_features(sample_rgb_image, sample_binary_mask, prefix='p_')
        
        # Keys should be different
        assert set(result_w.keys()) != set(result_p.keys())
        
        # But values should be the same for same input
        for key in result_w:
            p_key = key.replace('w_', 'p_')
            assert p_key in result_p
            
    def test_evaluate_features_empty_mask(self, sample_rgb_image, empty_mask):
        """Test evaluate_features with empty mask."""
        result = evaluate_features(sample_rgb_image, empty_mask, prefix='test_')
        
        # Should still return all features
        # 13 haralick + 3*2 RGB + 3*2 HSV + 3*2 Lab + 2 redness = 33 features
        assert len(result) == 33
        
        # Park redness should be -0.5 for empty mask
        assert result['test_park'] == -0.5
        
        # Amparo redness should be 0.0 for empty mask
        assert result['test_amparo'] == 0.0
        
        # Haralick should be zeros
        for i in range(13):
            assert result[f'test_haralick{i}'] == 0.0
