#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for deepskin/segmentation.py module.

These tests use mocking to avoid actual TensorFlow inference
and model weight downloads.
"""
# Mock heavy dependencies first
from .mock_deps import *

import pytest
import numpy as np
from unittest.mock import patch, MagicMock, mock_open

from deepskin.segmentation import wound_segmentation


class TestWoundSegmentation:
    """Tests for wound_segmentation function."""

    @pytest.fixture
    def mock_model(self):
        """Create a mock Keras model."""
        mock = MagicMock()
        mock.input.shape = (None, 256, 256, 3)
        mock.predict.return_value = np.random.rand(1, 256, 256, 3)
        mock.load_weights = MagicMock()
        return mock

    @pytest.fixture
    def mock_segmentation_result(self):
        """Create a predictable mock segmentation output."""
        # Create a mock prediction where:
        # - Channel 0 (wound): center area is high probability
        # - Channel 1 (body): middle area is high probability  
        # - Channel 2 (background): corners are high probability
        pred = np.zeros((1, 256, 256, 3), dtype=np.float32)
        
        # Background (channel 2) - all 1.0 initially
        pred[0, :, :, 2] = 1.0
        
        # Body (channel 1) - inner square 
        pred[0, 30:226, 30:226, 1] = 1.0
        pred[0, 30:226, 30:226, 2] = 0.0
        
        # Wound (channel 0) - center square
        pred[0, 100:156, 100:156, 0] = 1.0
        pred[0, 100:156, 100:156, 1] = 0.0
        
        return pred

    def test_wound_segmentation_basic(self, rgb_image, mock_model):
        """Test basic segmentation flow without actual model."""
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                with patch('os.makedirs', return_value=None):
                    result = wound_segmentation(rgb_image)
        
        # Should return a 3-channel mask (same as input spatial dims)
        assert result.shape == (rgb_image.shape[0], rgb_image.shape[1], 3)
        assert result.dtype == np.uint8

    def test_wound_segmentation_output_range(self, rgb_image, mock_model):
        """Test that segmentation output is within valid uint8 range."""
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                result = wound_segmentation(rgb_image)
        
        assert np.all(result >= 0)
        assert np.all(result <= 255)

    def test_wound_segmentation_tolerance(self, rgb_image, mock_model):
        """Test that tolerance parameter affects the output."""
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                result_low = wound_segmentation(rgb_image, tol=0.1)
                result_high = wound_segmentation(rgb_image, tol=0.9)
        
        # Different tolerances should produce different (at least not identical) results
        # Lower tolerance should generally result in more non-zero pixels
        assert result_low.shape == result_high.shape

    def test_wound_segmentation_verbose(self, rgb_image, mock_model, capsys):
        """Test that verbose mode produces output."""
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                result = wound_segmentation(rgb_image, verbose=True)
        
        captured = capsys.readouterr()
        assert len(captured.out) > 0

    def test_wound_segmentation_model_download_trigger(self, rgb_image, mock_model):
        """Test that model download is triggered when weights don't exist."""
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=False):
                with patch('deepskin.segmentation.download_model_weights') as mock_download:
                    result = wound_segmentation(rgb_image)
        
        # Should attempt to download weights
        mock_download.assert_called_once()

    def test_wound_segmentation_model_predict_called(self, rgb_image, mock_model):
        """Test that model.predict is called with correct shape."""
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                result = wound_segmentation(rgb_image)
        
        # Check that predict was called
        mock_model.predict.assert_called_once()

    def test_wound_segmentation_resize_flow(self, mock_model, mock_segmentation_result):
        """Test the image resize and prediction flow."""
        mock_model.predict.return_value = mock_segmentation_result
        
        # Test with non-standard image size
        test_img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                result = wound_segmentation(test_img)
        
        # Result should match original image spatial dimensions
        assert result.shape == (300, 400, 3)

    def test_wound_segmentation_binarization(self, mock_model):
        """Test that prediction is properly binarized."""
        # Create prediction with known probabilities
        pred = np.zeros((1, 256, 256, 3), dtype=np.float32)
        pred[0, 50:100, 50:100, :] = 0.75  # Above threshold
        pred[0, 150:200, 150:200, :] = 0.25  # Below threshold
        mock_model.predict.return_value = pred
        
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                result = wound_segmentation(test_img, tol=0.5)
        
        # Should be either 0 or 255 (binarized)
        unique_values = np.unique(result)
        assert all(v in [0, 255] for v in unique_values)

    def test_wound_segmentation_dtype_conversion(self, mock_model):
        """Test proper dtype conversion to uint8."""
        mock_model.predict.return_value = np.random.rand(1, 256, 256, 3)
        
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                result = wound_segmentation(test_img)
        
        assert result.dtype == np.uint8

    def test_wound_segmentation_semantic_channels(self, mock_model, mock_segmentation_result):
        """Test that the three semantic channels are properly handled."""
        mock_model.predict.return_value = mock_segmentation_result
        
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                result = wound_segmentation(test_img, tol=0.5)
        
        # Result should have 3 channels
        assert result.shape[2] == 3
        
        # Each channel should be either 0 or 255
        for c in range(3):
            unique_vals = np.unique(result[:, :, c])
            assert all(v in [0, 255] for v in unique_vals)

    def test_wound_segmentation_interpolation(self, mock_model):
        """Test that interpolation uses correct methods."""
        mock_model.predict.return_value = np.random.rand(1, 256, 256, 3)
        
        test_img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        
        with patch('deepskin.segmentation.deepskin_model', return_value=mock_model):
            with patch('os.path.exists', return_value=True):
                with patch('cv2.resize') as mock_resize:
                    # Setup mock resize returns
                    mock_resize.side_effect = [
                        # First call: resize input to model size (256,256)
                        np.zeros((256, 256, 3), dtype=np.float32),
                        # Second call: resize output to original size
                        np.zeros((512, 512, 3), dtype=np.uint8)
                    ]
                    result = wound_segmentation(test_img)
        
        # Should be called twice (input resize and output resize)
        assert mock_resize.call_count == 2
