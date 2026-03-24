# -*- coding: utf-8 -*-
"""
Tests for deepskin.segmentation module.

Note: These tests mock tensorflow to avoid heavy dependencies and long execution times.
"""

import numpy as np
import pytest
import cv2
from unittest import mock

from deepskin.segmentation import wound_segmentation


class MockModel:
    """Mock TensorFlow model for testing."""
    
    def __init__(self, output_shape=(1, 256, 256, 3)):
        self.output_shape = output_shape
        # Create a mock input shape
        self.input = mock.MagicMock()
        self.input.shape = (None, 256, 256, 3)
        
    def predict(self, x, verbose=0):
        """Mock predict that returns a simple segmentation output."""
        batch_size = x.shape[0]
        h, w = 256, 256
        # Create output with 3 channels (bg, body, wound)
        output = np.zeros((batch_size, h, w, 3), dtype=np.float32)
        # Simulate a wound in the center
        output[:, 100:156, 100:156, 2] = 0.8  # wound channel
        output[:, 50:206, 50:206, 1] = 0.6    # body channel
        output[:, :, :, 0] = 0.2              # bg channel
        return output
        
    def load_weights(self, filepath):
        """Mock load_weights - do nothing."""
        pass


class TestWoundSegmentation:
    """Tests for wound_segmentation function with mocked tensorflow."""
    
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_returns_array(self, mock_download, mock_exists, mock_model_fn, sample_rgb_image):
        """Test that segmentation returns a numpy array."""
        mock_exists.return_value = True
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        result = wound_segmentation(sample_rgb_image, tol=0.5, verbose=False)
        
        assert isinstance(result, np.ndarray)
        
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_output_shape(self, mock_download, mock_exists, mock_model_fn, sample_rgb_image):
        """Test that segmentation output matches input shape."""
        mock_exists.return_value = True
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        result = wound_segmentation(sample_rgb_image, tol=0.5, verbose=False)
        
        # Output should have same HxW as input, with 3 channels
        assert result.shape[0] == sample_rgb_image.shape[0]
        assert result.shape[1] == sample_rgb_image.shape[1]
        assert result.shape[2] == 3  # 3 channels (bg, body, wound)
        
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_returns_uint8(self, mock_download, mock_exists, mock_model_fn, sample_rgb_image):
        """Test that segmentation returns uint8 array."""
        mock_exists.return_value = True
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        result = wound_segmentation(sample_rgb_image, tol=0.5, verbose=False)
        
        assert result.dtype == np.uint8
        
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_binary_output(self, mock_download, mock_exists, mock_model_fn, sample_rgb_image):
        """Test that segmentation output is binary (0 or 255)."""
        mock_exists.return_value = True
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        result = wound_segmentation(sample_rgb_image, tol=0.5, verbose=False)
        
        # Values should be either 0 or 255
        unique_values = np.unique(result)
        assert all(v in [0, 255] for v in unique_values)
        
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_different_tol(self, mock_download, mock_exists, mock_model_fn, sample_rgb_image):
        """Test segmentation with different tolerance values."""
        mock_exists.return_value = True
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        result_low = wound_segmentation(sample_rgb_image, tol=0.3, verbose=False)
        result_high = wound_segmentation(sample_rgb_image, tol=0.7, verbose=False)
        
        # Both should return valid arrays
        assert isinstance(result_low, np.ndarray)
        assert isinstance(result_high, np.ndarray)
        assert result_low.shape == result_high.shape
        
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_downloads_weights_if_missing(self, mock_download, mock_exists, mock_model_fn, sample_rgb_image):
        """Test that segmentation downloads weights if not present."""
        mock_exists.return_value = False
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        wound_segmentation(sample_rgb_image, tol=0.5, verbose=False)
        
        # Should have called download_model_weights
        mock_download.assert_called_once()
        
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_with_verbose(self, mock_download, mock_exists, mock_model_fn, sample_rgb_image, capsys):
        """Test segmentation with verbose output."""
        mock_exists.return_value = True
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        result = wound_segmentation(sample_rgb_image, tol=0.5, verbose=True)
        
        captured = capsys.readouterr()
        # Should have printed progress messages
        assert isinstance(result, np.ndarray)


class TestSegmentationIntegration:
    """Integration-style tests for segmentation with mocked components."""
    
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_small_image(self, mock_download, mock_exists, mock_model_fn):
        """Test segmentation with a small image."""
        mock_exists.return_value = True
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        # Small image
        img = np.random.randint(0, 256, size=(32, 32, 3), dtype=np.uint8)
        
        result = wound_segmentation(img, tol=0.5, verbose=False)
        
        assert result.shape[0] == 32
        assert result.shape[1] == 32
        assert result.shape[2] == 3
        
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_large_image(self, mock_download, mock_exists, mock_model_fn):
        """Test segmentation with a large image."""
        mock_exists.return_value = True
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        # Large image
        img = np.random.randint(0, 256, size=(512, 512, 3), dtype=np.uint8)
        
        result = wound_segmentation(img, tol=0.5, verbose=False)
        
        assert result.shape[0] == 512
        assert result.shape[1] == 512
        assert result.shape[2] == 3
        
    @mock.patch('deepskin.segmentation.deepskin_model')
    @mock.patch('deepskin.segmentation.os.path.exists')
    @mock.patch('deepskin.segmentation.download_model_weights')
    def test_segmentation_rectangular_image(self, mock_download, mock_exists, mock_model_fn):
        """Test segmentation with a rectangular image."""
        mock_exists.return_value = True
        mock_model = MockModel()
        mock_model_fn.return_value = mock_model
        
        # Rectangular image
        img = np.random.randint(0, 256, size=(64, 128, 3), dtype=np.uint8)
        
        result = wound_segmentation(img, tol=0.5, verbose=False)
        
        assert result.shape[0] == 64
        assert result.shape[1] == 128
        assert result.shape[2] == 3
