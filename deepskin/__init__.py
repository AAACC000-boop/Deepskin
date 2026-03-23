#!/usr/bin/env python
# -*- coding: utf-8 -*-

from .__version__ import __version__
from .model import deepskin_model
from .model import MODEL_CHECKPOINT
from .checkpoints import download_model_weights
from .segmentation import wound_segmentation
from .segmentation import softmax_to_labels
from .segmentation import softmax_to_onehot
from .segmentation import softmax_to_rgb
from .segmentation import labels_to_rgb
from .segmentation import get_segmentation_output
from .features import evaluate_features
from .pwat import evaluate_PWAT_score
from .segmentation_report import generate_segmentation_report
from .segmentation_report import save_report
from .segmentation_report import compute_class_statistics
from .segmentation_report import compute_wound_bbox
from .segmentation_report import compute_wound_confidence

__author__  = ['Nico Curti']
__email__ = ['nico.curti2@unibo.it']
