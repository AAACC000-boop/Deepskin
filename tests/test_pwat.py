#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for deepskin/pwat.py module.
"""
# Mock heavy dependencies first
from .mock_deps import *

import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from deepskin.pwat import evaluate_PWAT_score


class TestEvaluatePWATScore:
    """Tests for evaluate_PWAT_score function."""

    def test_evaluate_pwat_score_basic(self, rgb_image, semantic_mask):
        """Test basic PWAT score calculation."""
        result = evaluate_PWAT_score(rgb_image, semantic_mask)
        
        # Should return a float
        assert isinstance(result, float)
        assert not np.isnan(result)

    def test_evaluate_pwat_score_verbose(self, rgb_image, semantic_mask, capsys):
        """Test that verbose mode produces output."""
        result = evaluate_PWAT_score(rgb_image, semantic_mask, verbose=True)
        
        captured = capsys.readouterr()
        # Should have some output when verbose=True
        assert len(captured.out) > 0

    def test_evaluate_pwat_score_different_ksize(self, rgb_image, semantic_mask):
        """Test that different kernel sizes may produce different results."""
        result_small = evaluate_PWAT_score(rgb_image, semantic_mask, ksize=(5, 5))
        result_large = evaluate_PWAT_score(rgb_image, semantic_mask, ksize=(20, 20))
        
        # Results could be different, but both should be valid floats
        assert isinstance(result_small, float)
        assert isinstance(result_large, float)
        assert not np.isnan(result_small)
        assert not np.isnan(result_large)

    def test_evaluate_pwat_score_with_mocked_features(self, rgb_image, semantic_mask):
        """Test PWAT calculation flow by mocking feature extraction."""
        # Create comprehensive mock feature dict with proper standardized values
        # To get score = bias, we need standardized features to be zero (after CENTER/SCALE adjusted)
        from deepskin.constants import Deepskin_CENTER, Deepskin_SCALE, Deepskin_PWAT_BIAS
        
        # Build features such that (v - CENTER) / SCALE = 0 => v = CENTER
        wound_features = {f'w_haralick{i}': Deepskin_CENTER.get(f'w_haralick{i}', 0.0) for i in range(13)}
        peri_features = {f'p_haralick{i}': Deepskin_CENTER.get(f'p_haralick{i}', 0.0) for i in range(13)}
        
        for c in ['R', 'G', 'B', 'H', 'S', 'S', 'V', 'L', 'a', 'b']:
            wound_features[f'w_avg{c}'] = Deepskin_CENTER.get(f'w_avg{c}', 0.0)
            wound_features[f'w_std{c}'] = Deepskin_CENTER.get(f'w_std{c}', 0.0)
            peri_features[f'p_avg{c}'] = Deepskin_CENTER.get(f'p_avg{c}', 0.0)
            peri_features[f'p_std{c}'] = Deepskin_CENTER.get(f'p_std{c}', 0.0)
        
        wound_features['w_park'] = Deepskin_CENTER.get('w_park', 0.0)
        wound_features['w_amparo'] = Deepskin_CENTER.get('w_amparo', 0.0)
        peri_features['p_park'] = Deepskin_CENTER.get('p_park', 0.0)
        peri_features['p_amparo'] = Deepskin_CENTER.get('p_amparo', 0.0)
        
        all_features = {**wound_features, **peri_features}
        
        with patch('deepskin.pwat.evaluate_features', return_value=all_features):
            result = evaluate_PWAT_score(rgb_image, semantic_mask)
            
            # With features equal to CENTER, standardized features should be zero
            # So PWAT score should be approximately the bias
            assert np.isclose(result, Deepskin_PWAT_BIAS, atol=0.1)  # Allow small tolerance due to rounding

    def test_evaluate_pwat_score_mask_channels(self, rgb_image):
        """Test that PWAT correctly splits semantic mask channels."""
        # Create a simple semantic mask
        mask = np.zeros((100, 100, 3), dtype=np.uint8)
        mask[20:80, 20:80, 2] = 255  # background
        mask[30:70, 30:70, 1] = 255  # body
        mask[30:70, 30:70, 2] = 0
        mask[40:60, 40:60, 0] = 255  # wound
        mask[40:60, 40:60, 1] = 0
        
        result = evaluate_PWAT_score(rgb_image, mask)
        
        assert isinstance(result, float)
        assert not np.isnan(result)

    def test_evaluate_pwat_score_periwound_mask(self, rgb_image, semantic_mask):
        """Test the periwound mask extraction flow."""
        # This tests that the function completes without errors
        result = evaluate_PWAT_score(rgb_image, semantic_mask, ksize=(10, 10))
        
        assert isinstance(result, float)
        # PWAT scores are typically around reasonable range
        assert -100 <= result <= 100  # Sanity check range

    def test_evaluate_pwat_score_empty_wound(self, rgb_image):
        """Test PWAT with empty wound mask."""
        # Create mask with empty wound channel
        mask = np.zeros((100, 100, 3), dtype=np.uint8)
        mask[:, :, 2] = 255  # all background
        mask[10:90, 10:90, 1] = 255  # body
        mask[10:90, 10:90, 2] = 0
        # wound channel (0) is all zeros
        
        # Should handle gracefully (empty wound mask case)
        result = evaluate_PWAT_score(rgb_image, mask)
        
        assert isinstance(result, float)
        assert not np.isnan(result)

    def test_evaluate_pwat_score_single_point_wound(self, rgb_image):
        """Test edge case with very small wound mask."""
        # Create mask with just a single pixel wound
        mask = np.zeros((100, 100, 3), dtype=np.uint8)
        mask[:, :, 2] = 255
        mask[10:90, 10:90, 1] = 255
        mask[10:90, 10:90, 2] = 0
        mask[50, 50, 0] = 255  # single pixel wound
        mask[50, 50, 1] = 0
        
        result = evaluate_PWAT_score(rgb_image, mask)
        
        assert isinstance(result, float)
        assert not np.isnan(result)

    def test_evaluate_pwat_score_internal_flow(self, rgb_image, semantic_mask):
        """Test the internal flow of PWAT calculation."""
        # Track that evaluate_features is called twice (wound and periwound)
        with patch('deepskin.pwat.evaluate_features') as mock_eval:
            # Create comprehensive mock feature dict
            mock_features = {}
            # Add all required features with zero values
            for prefix in ['w_', 'p_']:
                for i in range(13):
                    mock_features[f'{prefix}haralick{i}'] = 0.0
                for c in ['R', 'G', 'B', 'H', 'S', 'V', 'L', 'a', 'b']:
                    mock_features[f'{prefix}avg{c}'] = 0.0
                    mock_features[f'{prefix}std{c}'] = 0.0
                mock_features[f'{prefix}park'] = 0.0
                mock_features[f'{prefix}amparo'] = 0.0
            
            mock_eval.return_value = mock_features
            
            result = evaluate_PWAT_score(rgb_image, semantic_mask)
            
            # Should be called twice: once for wound, once for periwound
            assert mock_eval.call_count == 2
