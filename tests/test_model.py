# -*- coding: utf-8 -*-
"""
Tests for deepskin.model module.

Note: These tests mock tensorflow to avoid heavy dependencies.
"""

import numpy as np
import pytest
from unittest import mock

from deepskin.model import MODEL_CHECKPOINT


class TestModelCheckpoint:
    """Tests for MODEL_CHECKPOINT constant."""
    
    def test_model_checkpoint_is_string(self):
        """Test that MODEL_CHECKPOINT is a string."""
        assert isinstance(MODEL_CHECKPOINT, str)
        
    def test_model_checkpoint_not_empty(self):
        """Test that MODEL_CHECKPOINT is not empty."""
        assert len(MODEL_CHECKPOINT) > 0
        
    def test_model_checkpoint_looks_like_drive_id(self):
        """Test that MODEL_CHECKPOINT looks like a Google Drive ID."""
        # Google Drive IDs are typically alphanumeric strings
        assert MODEL_CHECKPOINT.replace('-', '').replace('_', '').isalnum()


class TestDeepskinModel:
    """Tests for deepskin_model function with mocked tensorflow."""
    
    @mock.patch('deepskin.model.tf')
    @mock.patch('sys.stdout', new_callable=mock.MagicMock)
    def test_model_creation(self, mock_stdout, mock_tf):
        """Test that model creation is attempted with mocked TF."""
        from deepskin.model import deepskin_model
        
        # Setup comprehensive mock for tf
        mock_encoder = mock.MagicMock()
        mock_output = mock.MagicMock()
        mock_output.dtype.name = 'float32'
        mock_encoder.output = mock_output
        mock_layer_output = mock.MagicMock()
        mock_layer_output.dtype.name = 'float32'
        mock_encoder.get_layer.return_value.output = mock_layer_output
        mock_tf.keras.applications.efficientnet.EfficientNetB3.return_value = mock_encoder
        
        # Mock all layer types
        mock_layer = mock.MagicMock()
        mock_layer.return_value = mock.MagicMock(dtype=mock.MagicMock(name='float32'))
        mock_tf.keras.layers.Conv2DTranspose = mock_layer
        mock_tf.keras.layers.Conv2D = mock_layer
        mock_tf.keras.layers.BatchNormalization = mock_layer
        mock_tf.keras.layers.Activation = mock_layer
        mock_tf.keras.layers.Concatenate = mock_layer
        
        mock_model_instance = mock.MagicMock()
        mock_tf.keras.models.Model.return_value = mock_model_instance
        
        # Should not raise
        result = deepskin_model(verbose=False)
        
        # Verify EfficientNetB3 was called (model creation was attempted)
        mock_tf.keras.applications.efficientnet.EfficientNetB3.assert_called_once()
        
    @mock.patch('deepskin.model.tf')
    @mock.patch('sys.stdout', new_callable=mock.MagicMock)
    def test_model_creation_verbose(self, mock_stdout, mock_tf):
        """Test model creation with verbose output."""
        from deepskin.model import deepskin_model
        
        mock_encoder = mock.MagicMock()
        mock_output = mock.MagicMock()
        mock_output.dtype.name = 'float32'
        mock_encoder.output = mock_output
        mock_layer_output = mock.MagicMock()
        mock_layer_output.dtype.name = 'float32'
        mock_encoder.get_layer.return_value.output = mock_layer_output
        mock_tf.keras.applications.efficientnet.EfficientNetB3.return_value = mock_encoder
        
        mock_layer = mock.MagicMock()
        mock_layer.return_value = mock.MagicMock(dtype=mock.MagicMock(name='float32'))
        mock_tf.keras.layers.Conv2DTranspose = mock_layer
        mock_tf.keras.layers.Conv2D = mock_layer
        mock_tf.keras.layers.BatchNormalization = mock_layer
        mock_tf.keras.layers.Activation = mock_layer
        mock_tf.keras.layers.Concatenate = mock_layer
        
        mock_model_instance = mock.MagicMock()
        mock_tf.keras.models.Model.return_value = mock_model_instance
        
        result = deepskin_model(verbose=True)
        
        # Verify model creation was attempted
        mock_tf.keras.applications.efficientnet.EfficientNetB3.assert_called_once()


class TestDecoderBlock:
    """Tests for decoder block functions."""
    
    @mock.patch('deepskin.model.tf.keras.layers.Conv2DTranspose')
    @mock.patch('deepskin.model.tf.keras.layers.BatchNormalization')
    @mock.patch('deepskin.model.tf.keras.layers.Activation')
    def test_transpose_bn_block(self, mock_activation, mock_bn, mock_conv2dtranspose):
        """Test transpose_bn_block creation."""
        from deepskin.model import transpose_bn_block
        
        mock_inputs = mock.MagicMock()
        mock_output = mock.MagicMock()
        mock_conv2dtranspose.return_value = mock_output
        mock_bn.return_value = mock_output
        mock_activation.return_value = mock_output
        
        result = transpose_bn_block(mock_inputs, filters=64, stage=0)
        
        # Verify layers were created
        mock_conv2dtranspose.assert_called_once()
        mock_bn.assert_called_once()
        mock_activation.assert_called_once()
        
    @mock.patch('deepskin.model.tf.keras.layers.Conv2D')
    @mock.patch('deepskin.model.tf.keras.layers.BatchNormalization')
    @mock.patch('deepskin.model.tf.keras.layers.Activation')
    def test_conv_bn_block(self, mock_activation, mock_bn, mock_conv2d):
        """Test conv_bn_block creation."""
        from deepskin.model import conv_bn_block
        
        mock_inputs = mock.MagicMock()
        mock_output = mock.MagicMock()
        mock_conv2d.return_value = mock_output
        mock_bn.return_value = mock_output
        mock_activation.return_value = mock_output
        
        result = conv_bn_block(mock_inputs, filters=64, stage=0)
        
        # Verify layers were created
        mock_conv2d.assert_called_once()
        mock_bn.assert_called_once()
        mock_activation.assert_called_once()
