#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from .model import deepskin_model
from .model import MODEL_CHECKPOINT
from .checkpoints import download_model_weights

import cv2
import numpy as np
from time import time as now
from typing import Tuple, Dict, Optional, Union

from .constants import CRLF
from .constants import IMG_SIZE
from .constants import RESET_COLOR_CODE
from .constants import GREEN_COLOR_CODE

__author__  = ['Nico Curti']
__email__ = ['nico.curti2@unibo.it']

__all__ = [
  'wound_segmentation',
  'softmax_to_labels',
  'softmax_to_onehot',
  'softmax_to_rgb',
  'labels_to_rgb',
  'get_segmentation_output',
]

CLASS_NAMES = ['background', 'body', 'wound']
CLASS_COLORS = np.array([
  [0, 0, 255],
  [0, 255, 0],
  [255, 0, 0]
], dtype=np.uint8)


def softmax_to_labels(softmax_output: np.ndarray) -> np.ndarray:
  '''
  Convert softmax output to single-label semantic segmentation.

  Each pixel is assigned to the class with the highest probability.

  Parameters
  ----------
    softmax_output : np.ndarray
      Softmax output from the model with shape (H, W, 3).
      Channel order: background (0), body (1), wound (2).

  Returns
  -------
    labels : np.ndarray
      2D integer label map with shape (H, W).
      Values: 0=background, 1=body, 2=wound.
  '''
  labels = np.argmax(softmax_output, axis=-1).astype(np.uint8)
  return labels


def softmax_to_onehot(softmax_output: np.ndarray,
                      threshold: float = 0.5) -> np.ndarray:
  '''
  Convert softmax output to one-hot encoded mask.

  Parameters
  ----------
    softmax_output : np.ndarray
      Softmax output from the model with shape (H, W, 3).

    threshold : float (default := 0.5)
      Threshold for binarization.

  Returns
  -------
    onehot : np.ndarray
      One-hot encoded mask with shape (H, W, 3).
      Values are 0 or 255 (uint8).
  '''
  onehot = np.where(softmax_output > threshold, 255, 0).astype(np.uint8)
  return onehot


def softmax_to_rgb(softmax_output: np.ndarray,
                   threshold: float = 0.5) -> np.ndarray:
  '''
  Convert softmax output to RGB mask for visualization.

  Parameters
  ----------
    softmax_output : np.ndarray
      Softmax output from the model with shape (H, W, 3).

    threshold : float (default := 0.5)
      Threshold for binarization.

  Returns
  -------
    rgb_mask : np.ndarray
      RGB mask with shape (H, W, 3).
      Colors: Blue=background, Green=body, Red=wound.
  '''
  onehot = softmax_to_onehot(softmax_output, threshold)
  rgb_mask = onehot[..., ::-1]
  return rgb_mask


def labels_to_rgb(labels: np.ndarray) -> np.ndarray:
  '''
  Convert label map to RGB mask for visualization.

  Parameters
  ----------
    labels : np.ndarray
      2D integer label map with shape (H, W).

  Returns
  -------
    rgb_mask : np.ndarray
      RGB mask with shape (H, W, 3).
  '''
  rgb_mask = CLASS_COLORS[labels]
  return rgb_mask


def get_segmentation_output(softmax_output: np.ndarray,
                            output_format: str = 'rgb',
                            threshold: float = 0.5,
                            original_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
  '''
  Get segmentation output in the specified format.

  Parameters
  ----------
    softmax_output : np.ndarray
      Softmax output from the model with shape (H, W, 3).

    output_format : str (default := 'rgb')
      Output format: 'labels', 'onehot', or 'rgb'.

    threshold : float (default := 0.5)
      Threshold for binarization (used for 'onehot' and 'rgb' formats).

    original_size : Optional[Tuple[int, int]]
      If provided, resize output to (width, height).

  Returns
  -------
    output : np.ndarray
      Segmentation output in the specified format.
  '''
  output_format = output_format.lower()

  if output_format == 'labels':
    output = softmax_to_labels(softmax_output)
  elif output_format == 'onehot':
    output = softmax_to_onehot(softmax_output, threshold)
  elif output_format == 'rgb':
    output = softmax_to_rgb(softmax_output, threshold)
  else:
    raise ValueError(f"Unknown output format: {output_format}. "
                     f"Supported formats: 'labels', 'onehot', 'rgb'")

  if original_size is not None:
    interpolation = cv2.INTER_NEAREST_EXACT
    if len(output.shape) == 2:
      output = cv2.resize(output, dsize=original_size, interpolation=interpolation)
    else:
      output = cv2.resize(output, dsize=original_size, interpolation=interpolation)

  return output


def wound_segmentation(img: np.ndarray,
                       tol: float = 0.5,
                       verbose: bool = False,
                       output_format: str = 'rgb',
                       return_softmax: bool = False
                       ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
  '''
  Perform the semantic image segmentation using the
  Deepskin semantic model.

  Parameters
  ----------
    img : np.ndarray
      Input image to analyze in RGB format

    tol : float (default := 0.5)
      Threshold to apply on the resulting mask for the
      output binarization

    verbose : bool (default := False)
      Enable/Disable the logging of the steps

    output_format : str (default := 'rgb')
      Output format: 'labels', 'onehot', or 'rgb'.
      - 'labels': 2D integer label map (0=background, 1=body, 2=wound)
      - 'onehot': 3-channel one-hot encoded mask (0 or 255)
      - 'rgb': 3-channel RGB mask for visualization

    return_softmax : bool (default := False)
      If True, also return the raw softmax probabilities.

  Returns
  -------
    pred : np.ndarray
      Output segmentation mask in the specified format.

    softmax_probs : np.ndarray (optional)
      Raw softmax probabilities, only returned if return_softmax=True.
  '''

  tic = now()
  step = 'Perform the semantic image segmentation... '

  if verbose:
    print(f'{step}',
      end='\r',
      flush=True,
    )

  model = deepskin_model(
    verbose=False
  )

  local = os.path.dirname(os.path.abspath(__file__))
  weightspath = os.path.join(
    local,
    '..',
    'checkpoints',
    'efficientnetb3_deepskin_semantic.h5'
  )
  if not os.path.exists(weightspath):
    download_model_weights(
      Id=MODEL_CHECKPOINT,
      model_name = 'efficientnetb3_deepskin_semantic'
    )

  model.load_weights(weightspath)

  _, h, w, c = model.input.shape

  if verbose:
    print(f'{CRLF}{step} {GREEN_COLOR_CODE}[1/3] pre-process the input image{RESET_COLOR_CODE}',
      end='',
      flush=True,
    )
  resized = cv2.resize(
    img,
    dsize=(h, w),
    interpolation=cv2.INTER_CUBIC
  )
  resized = np.float32(resized)
  resized *= 1. / 255
  resized = resized.reshape(1, *resized.shape)

  if verbose:
    print(f'{CRLF}{step} {GREEN_COLOR_CODE}[2/3] apply the segmentation model{RESET_COLOR_CODE}',
      end='',
      flush=True,
    )
  pred = model.predict(resized, verbose=0)
  pred = np.squeeze(pred)

  if verbose:
    print(f'{CRLF}{step} {GREEN_COLOR_CODE}[3/3] post-process the segmentation mask{RESET_COLOR_CODE}',
      end='',
      flush=True,
    )

  original_size = (img.shape[1], img.shape[0])

  if output_format == 'rgb':
    pred_output = np.where(pred > tol, 255, 0)
    pred_output = np.uint8(pred_output)
    pred_output = cv2.resize(
      pred_output,
      dsize=original_size,
      interpolation=cv2.INTER_NEAREST_EXACT
    )
  else:
    pred_output = get_segmentation_output(
      softmax_output=pred,
      output_format=output_format,
      threshold=tol,
      original_size=original_size
    )

  softmax_resized = None
  if return_softmax:
    softmax_resized = cv2.resize(
      pred,
      dsize=original_size,
      interpolation=cv2.INTER_LINEAR
    )

  toc = now()
  if verbose:
    print(f'{CRLF}{step} {GREEN_COLOR_CODE}[DONE]{RESET_COLOR_CODE} ({toc - tic:.3f} sec)                  ',
      end='\n',
      flush=True,
    )

  if return_softmax:
    return pred_output, softmax_resized
  return pred_output
