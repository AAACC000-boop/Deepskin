#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for deepskin/features.py module.
"""
# Mock heavy dependencies first
from .mock_deps import *

import pytest
import numpy as np
import cv2

from deepskin.features import (
    get_haralick,
    get_rgb_channel_stats,
    get_hsv_channel_stats,
    get_lab_channel_stats,
    get_park_redness,
    get_amparo_redness,
    evaluate_features
)


class TestGetHaralick:
    """Tests for get_haralick function."""

    def test_get_haralick_basic(self, rgb_image, binary_mask):
        """Test basic Haralick feature extraction."""
        masked = cv2.bitwise_and(rgb_image, rgb_image, mask=binary_mask)
        result = get_haralick(masked)
        
        # Haralick features should return 13 values
        assert result.shape == (13,)
        assert result.dtype == np.float32

    def test_get_haralick_empty_mask(self, rgb_image, empty_mask):
        """Test Haralick with empty mask returns zeros."""
        masked = cv2.bitwise_and(rgb_image, rgb_image, mask=empty_mask)
        result = get_haralick(masked)
        
        # Should return zeros when mask is empty
        assert result.shape == (13,)
        assert np.all(result == 0)

    def test_get_haralick_output_range(self, rgb_image, binary_mask):
        """Test Haralick output range."""
        masked = cv2.bitwise_and(rgb_image, rgb_image, mask=binary_mask)
        result = get_haralick(masked)
        
        # Just ensure no NaN or inf values
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))


class TestRGBChannelStats:
    """Tests for get_rgb_channel_stats function."""

    def test_get_rgb_channel_stats_basic(self, rgb_image, binary_mask):
        """Test basic RGB stats extraction."""
        avg, std = get_rgb_channel_stats(rgb_image, binary_mask)
        
        # Should return (3,1) arrays for avg and std (R, G, B)
        assert avg.shape == (3, 1)
        assert std.shape == (3, 1)

    def test_get_rgb_channel_stats_range(self, rgb_image, binary_mask):
        """Test RGB stats are normalized to [0, 1] range."""
        avg, std = get_rgb_channel_stats(rgb_image, binary_mask)
        
        # Values should be in [0, 1] since normalized
        assert np.all(avg >= 0)
        assert np.all(avg <= 1)
        assert np.all(std >= 0)

    def test_get_rgb_channel_stats_uniform_image(self, binary_mask):
        """Test RGB stats with uniform color."""
        # Create uniform color image
        img = np.full((100, 100, 3), 128, dtype=np.uint8)
        avg, std = get_rgb_channel_stats(img, binary_mask)
        
        # All channels should have same average
        assert np.allclose(avg, 128/255, atol=0.01)
        # Std should be close to zero for uniform image
        assert np.all(std < 0.01)


class TestHSVChannelStats:
    """Tests for get_hsv_channel_stats function."""

    def test_get_hsv_channel_stats_basic(self, rgb_image, binary_mask):
        """Test basic HSV stats extraction."""
        avg, std = get_hsv_channel_stats(rgb_image, binary_mask)
        
        # Should return (3,1) arrays for avg and std (H, S, V)
        assert avg.shape == (3, 1)
        assert std.shape == (3, 1)

    def test_get_hsv_channel_stats_range(self, rgb_image, binary_mask):
        """Test HSV stats are normalized to [0, 1] range."""
        avg, std = get_hsv_channel_stats(rgb_image, binary_mask)
        
        assert np.all(avg >= 0)
        assert np.all(avg <= 1)
        assert np.all(std >= 0)


class TestLabChannelStats:
    """Tests for get_lab_channel_stats function."""

    def test_get_lab_channel_stats_basic(self, rgb_image, binary_mask):
        """Test basic Lab stats extraction."""
        avg, std = get_lab_channel_stats(rgb_image, binary_mask)
        
        # Should return (3,1) arrays for avg and std (L, a, b)
        assert avg.shape == (3, 1)
        assert std.shape == (3, 1)

    def test_get_lab_channel_stats_range(self, rgb_image, binary_mask):
        """Test Lab stats are normalized to [0, 1] range."""
        avg, std = get_lab_channel_stats(rgb_image, binary_mask)
        
        assert np.all(avg >= 0)
        assert np.all(avg <= 1)
        assert np.all(std >= 0)


class TestGetParkRedness:
    """Tests for get_park_redness function."""

    def test_get_park_redness_basic(self, rgb_image, binary_mask):
        """Test basic Park redness calculation."""
        result = get_park_redness(rgb_image, binary_mask)
        
        # Should return a float
        assert isinstance(result, float)
        
        # Park redness should be in range [-0.5, 1] according to formula
        # But actual range depends on image content, just check not NaN
        assert not np.isnan(result)

    def test_get_park_redness_empty_mask(self, rgb_image, empty_mask):
        """Test Park redness with empty mask returns -0.5."""
        result = get_park_redness(rgb_image, empty_mask)
        
        # Should return -0.5 when mask is empty
        assert result == -0.5

    def test_get_park_redness_range(self, rgb_image, binary_mask):
        """Test Park redness expected range."""
        result = get_park_redness(rgb_image, binary_mask)
        
        # Formula says range [-.5, 1], allow some tolerance
        assert -0.6 <= result <= 1.1


class TestGetAmparoRedness:
    """Tests for get_amparo_redness function."""

    def test_get_amparo_redness_basic(self, rgb_image, binary_mask):
        """Test basic Amparo redness calculation."""
        result = get_amparo_redness(rgb_image, binary_mask)
        
        # Should return a float
        assert isinstance(result, float)
        assert not np.isnan(result)

    def test_get_amparo_redness_empty_mask(self, rgb_image, empty_mask):
        """Test Amparo redness with empty mask returns 0.0."""
        result = get_amparo_redness(rgb_image, empty_mask)
        
        # Should return 0.0 when mask is empty
        assert result == 0.0

    def test_get_amparo_redness_range(self, rgb_image, binary_mask):
        """Test Amparo redness expected range [0, 1]."""
        result = get_amparo_redness(rgb_image, binary_mask)
        
        # According to formula, range should be [0, 1]
        assert 0.0 <= result <= 1.0


class TestEvaluateFeatures:
    """Tests for evaluate_features function."""

    def test_evaluate_features_basic(self, rgb_image, binary_mask):
        """Test basic feature evaluation."""
        prefix = 'test_'
        features = evaluate_features(rgb_image, binary_mask, prefix=prefix)
        
        # Should return a dictionary
        assert isinstance(features, dict)
        
        # Check expected feature groups are present (count them)
        # Haralick: 13 features
        # RGB: avg (3) + std (3) = 6
        # HSV: avg (3) + std (3) = 6  
        # Lab: avg (3) + std (3) = 6
        # Park: 1
        # Amparo: 1
        # Total: 13 + 6 + 6 + 6 + 1 + 1 = 33 features
        assert len(features) == 33

    def test_evaluate_features_prefix(self, rgb_image, binary_mask):
        """Test that prefix is correctly applied to feature names."""
        prefix = 'wound_'
        features = evaluate_features(rgb_image, binary_mask, prefix=prefix)
        
        # All keys should start with prefix
        for key in features.keys():
            assert key.startswith(prefix)

    def test_evaluate_features_feature_types(self, rgb_image, binary_mask):
        """Test that all feature values are floats."""
        features = evaluate_features(rgb_image, binary_mask, prefix='test_')
        
        for value in features.values():
            assert isinstance(value, (float, np.floating))

    def test_evaluate_features_no_nan(self, rgb_image, binary_mask):
        """Test that no NaN values are present in features."""
        features = evaluate_features(rgb_image, binary_mask, prefix='test_')
        
        for value in features.values():
            assert not np.isnan(value)

    def test_evaluate_features_empty_mask(self, rgb_image, empty_mask):
        """Test feature evaluation with empty mask."""
        features = evaluate_features(rgb_image, empty_mask, prefix='test_')
        
        # Should still return dict with features
        assert isinstance(features, dict)
        assert len(features) == 33
        
        # Values should be computable (no exceptions)
        for value in features.values():
            assert not np.isnan(value)

    def test_evaluate_features_has_all_groups(self, rgb_image, binary_mask):
        """Test that all expected feature groups are present."""
        prefix = 'test_'
        features = evaluate_features(rgb_image, binary_mask, prefix=prefix)
        
        # Check Haralick features (13)
        haralick_keys = [k for k in features.keys() if 'haralick' in k]
        assert len(haralick_keys) == 13
        
        # Check RGB features
        rgb_keys = [k for k in features.keys() if any(c in k for c in ['R', 'G', 'B'])]
        assert len(rgb_keys) == 6  # avg and std for R, G, B
        
        # Check HSV features
        hsv_keys = [k for k in features.keys() if any(c in k for c in ['H', 'S', 'V'])]
        assert len(hsv_keys) == 6  # avg and std for H, S, V
        
        # Check Lab features (more precise matching to avoid false positives)
        lab_chars = ['L', 'a', 'b']
        lab_keys = []
        for k in features.keys():
            # Check if it's a Lab channel
            if k.endswith(('avgL', 'avga', 'avgb', 'stdL', 'stda', 'stdb')):
                lab_keys.append(k)
        assert len(lab_keys) == 6  # avg and std for L, a, b
        
        # Check redness features
        assert f'{prefix}park' in features
        assert f'{prefix}amparo' in features
