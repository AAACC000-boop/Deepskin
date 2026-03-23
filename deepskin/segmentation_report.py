#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple, Any

__author__  = ['Nico Curti']
__email__ = ['nico.curti2@unibo.it']

__all__ = [
  'generate_segmentation_report',
  'compute_class_statistics',
  'compute_wound_bbox',
  'compute_wound_confidence',
]

CLASS_NAMES = ['background', 'body', 'wound']


def compute_class_statistics(labels: np.ndarray) -> Dict[str, Dict[str, Any]]:
  '''
  Compute pixel statistics for each class.

  Parameters
  ----------
    labels : np.ndarray
      2D integer label map with shape (H, W).

  Returns
  -------
    stats : Dict[str, Dict[str, Any]]
      Statistics for each class including pixel count and area ratio.
  '''
  total_pixels = labels.size
  stats = {}

  for class_id, class_name in enumerate(CLASS_NAMES):
    pixel_count = int(np.sum(labels == class_id))
    area_ratio = pixel_count / total_pixels if total_pixels > 0 else 0.0

    stats[class_name] = {
      'pixel_count': pixel_count,
      'area_ratio': round(area_ratio, 6)
    }

  return stats


def compute_wound_bbox(labels: np.ndarray) -> Optional[Dict[str, int]]:
  '''
  Compute bounding box for wound region.

  Parameters
  ----------
    labels : np.ndarray
      2D integer label map with shape (H, W).

  Returns
  -------
    bbox : Optional[Dict[str, int]]
      Bounding box as {'x_min', 'y_min', 'x_max', 'y_max', 'width', 'height'}.
      Returns None if no wound detected.
  '''
  wound_mask = (labels == 2).astype(np.uint8) * 255

  if cv2.countNonZero(wound_mask) == 0:
    return None

  contours, _ = cv2.findContours(
    wound_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
  )

  if not contours:
    return None

  all_points = np.vstack(contours)
  x, y, w, h = cv2.boundingRect(all_points)

  return {
    'x_min': int(x),
    'y_min': int(y),
    'x_max': int(x + w),
    'y_max': int(y + h),
    'width': int(w),
    'height': int(h)
  }


def compute_wound_confidence(softmax_probs: np.ndarray,
                             labels: np.ndarray) -> Optional[float]:
  '''
  Compute average confidence for wound region.

  Parameters
  ----------
    softmax_probs : np.ndarray
      Softmax probabilities with shape (H, W, 3).

    labels : np.ndarray
      2D integer label map with shape (H, W).

  Returns
  -------
    confidence : Optional[float]
      Average wound confidence. Returns None if no wound detected.
  '''
  wound_mask = labels == 2

  if not np.any(wound_mask):
    return None

  wound_probs = softmax_probs[..., 2][wound_mask]
  avg_confidence = float(np.mean(wound_probs))

  return round(avg_confidence, 6)


def generate_segmentation_report(labels: np.ndarray,
                                 softmax_probs: Optional[np.ndarray] = None,
                                 image_size: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
  '''
  Generate a comprehensive segmentation analysis report.

  Parameters
  ----------
    labels : np.ndarray
      2D integer label map with shape (H, W).

    softmax_probs : Optional[np.ndarray]
      Softmax probabilities with shape (H, W, 3).
      If provided, wound confidence will be computed.

    image_size : Optional[Tuple[int, int]]
      Original image size as (width, height).

  Returns
  -------
    report : Dict[str, Any]
      JSON-serializable report containing:
      - class_statistics: pixel count and area ratio for each class
      - wound_detected: boolean indicating if wound was found
      - wound_bbox: bounding box of wound region (if detected)
      - wound_confidence: average confidence score (if softmax provided)
      - image_size: original image dimensions (if provided)
  '''
  report = {}

  class_stats = compute_class_statistics(labels)
  report['class_statistics'] = class_stats

  wound_detected = class_stats['wound']['pixel_count'] > 0
  report['wound_detected'] = wound_detected

  if wound_detected:
    bbox = compute_wound_bbox(labels)
    if bbox is not None:
      report['wound_bbox'] = bbox
  else:
    report['wound_bbox'] = None

  if softmax_probs is not None:
    confidence = compute_wound_confidence(softmax_probs, labels)
    report['wound_confidence'] = confidence
  else:
    report['wound_confidence'] = None

  if image_size is not None:
    report['image_size'] = {
      'width': image_size[0],
      'height': image_size[1]
    }
  else:
    report['image_size'] = {
      'width': labels.shape[1],
      'height': labels.shape[0]
    }

  report['total_pixels'] = int(labels.size)

  return report


def save_report(report: Dict[str, Any],
                filepath: str,
                indent: int = 2) -> None:
  '''
  Save segmentation report to JSON file.

  Parameters
  ----------
    report : Dict[str, Any]
      Segmentation report dictionary.

    filepath : str
      Output file path.

    indent : int (default := 2)
      JSON indentation level.
  '''
  with open(filepath, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=indent, ensure_ascii=False)
