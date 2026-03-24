#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Mock external dependencies to avoid installing heavy packages.
"""
import sys
import numpy as np
from unittest.mock import MagicMock, create_autospec

# Create mock for tensorflow and related modules
mock_tf = MagicMock()
mock_keras = MagicMock()
mock_layers = MagicMock()
mock_models = MagicMock()
mock_apps = MagicMock()
mock_efficientnet = MagicMock()

# Setup EfficientNetB3 mock
mock_efficientnet.EfficientNetB3.return_value = MagicMock(
    output=MagicMock(shape=(None, 32, 32, 1536)),
    get_layer=MagicMock(return_value=MagicMock(output=MagicMock(shape=(None, 32, 32, 1536))))
)

mock_apps.efficientnet = mock_efficientnet
mock_keras.layers = mock_layers
mock_keras.models = mock_models
mock_tf.keras = mock_keras
mock_tf.keras.applications = mock_apps

# Make Layer objects
mock_layers.Conv2DTranspose = MagicMock(return_value=MagicMock(shape=(None, 64, 64, 256)))
mock_layers.BatchNormalization = MagicMock(return_value=MagicMock(shape=(None, 64, 64, 256)))
mock_layers.Activation = MagicMock(return_value=MagicMock(shape=(None, 64, 64, 256)))
mock_layers.Conv2D = MagicMock(return_value=MagicMock(shape=(None, 64, 64, 256)))
mock_layers.Concatenate = MagicMock(return_value=MagicMock(shape=(None, 64, 64, 512)))
mock_layers.Input = MagicMock(return_value=MagicMock(shape=(None, 256, 256, 3)))
mock_layers.Softmax = MagicMock()

# Mock model
mock_model = MagicMock()
mock_model.input.shape = (None, 256, 256, 3)
mock_model.predict.return_value = np.random.rand(1, 256, 256, 3).astype(np.float32)
mock_models.Model = MagicMock(return_value=mock_model)

sys.modules['tensorflow'] = mock_tf
sys.modules['tensorflow.keras'] = mock_keras
sys.modules['tensorflow.keras.layers'] = mock_layers
sys.modules['tensorflow.keras.models'] = mock_models
sys.modules['tensorflow.keras.applications'] = mock_apps
sys.modules['tensorflow.keras.applications.efficientnet'] = mock_efficientnet

# Mock mahotas
mock_mahotas = MagicMock()
mock_mahotas.features = MagicMock()
# Make haralick return a real numpy array - with return_mean=True it should be (13,)
mock_mahotas.features.haralick.return_value = np.zeros(13, dtype=np.float32)  

sys.modules['mahotas'] = mock_mahotas
sys.modules['mahotas.features'] = mock_mahotas.features

# Mock gdown (used in checkpoints)
mock_gdown = MagicMock()
mock_gdown.download = MagicMock(return_value=True)
sys.modules['gdown'] = mock_gdown
