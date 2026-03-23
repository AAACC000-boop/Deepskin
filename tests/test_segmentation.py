#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np
import json


class TestSegmentationPostprocess(unittest.TestCase):
    '''Test segmentation post-processing functions without tensorflow dependency'''

    def setUp(self):
        self.CLASS_NAMES = ['background', 'body', 'wound']
        self.CLASS_COLORS = np.array([
            [0, 0, 255],
            [0, 255, 0],
            [255, 0, 0]
        ], dtype=np.uint8)

    def softmax_to_labels(self, softmax_output):
        labels = np.argmax(softmax_output, axis=-1).astype(np.uint8)
        return labels

    def softmax_to_onehot(self, softmax_output, threshold=0.5):
        onehot = np.where(softmax_output > threshold, 255, 0).astype(np.uint8)
        return onehot

    def softmax_to_rgb(self, softmax_output, threshold=0.5):
        onehot = self.softmax_to_onehot(softmax_output, threshold)
        rgb_mask = onehot[..., ::-1]
        return rgb_mask

    def labels_to_rgb(self, labels):
        rgb_mask = self.CLASS_COLORS[labels]
        return rgb_mask

    def compute_class_statistics(self, labels):
        total_pixels = labels.size
        stats = {}
        for class_id, class_name in enumerate(self.CLASS_NAMES):
            pixel_count = int(np.sum(labels == class_id))
            area_ratio = pixel_count / total_pixels if total_pixels > 0 else 0.0
            stats[class_name] = {
                'pixel_count': pixel_count,
                'area_ratio': round(area_ratio, 6)
            }
        return stats

    def compute_wound_bbox(self, labels):
        import cv2
        wound_mask = (labels == 2).astype(np.uint8) * 255
        if cv2.countNonZero(wound_mask) == 0:
            return None
        contours, _ = cv2.findContours(
            wound_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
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

    def compute_wound_confidence(self, softmax_probs, labels):
        wound_mask = labels == 2
        if not np.any(wound_mask):
            return None
        wound_probs = softmax_probs[..., 2][wound_mask]
        avg_confidence = float(np.mean(wound_probs))
        return round(avg_confidence, 6)

    def generate_segmentation_report(self, labels, softmax_probs=None, image_size=None):
        report = {}
        class_stats = self.compute_class_statistics(labels)
        report['class_statistics'] = class_stats
        wound_detected = class_stats['wound']['pixel_count'] > 0
        report['wound_detected'] = wound_detected
        if wound_detected:
            bbox = self.compute_wound_bbox(labels)
            if bbox is not None:
                report['wound_bbox'] = bbox
        else:
            report['wound_bbox'] = None
        if softmax_probs is not None:
            confidence = self.compute_wound_confidence(softmax_probs, labels)
            report['wound_confidence'] = confidence
        else:
            report['wound_confidence'] = None
        if image_size is not None:
            report['image_size'] = {'width': image_size[0], 'height': image_size[1]}
        else:
            report['image_size'] = {'width': labels.shape[1], 'height': labels.shape[0]}
        report['total_pixels'] = int(labels.size)
        return report


class TestSoftmaxToLabels(TestSegmentationPostprocess):
    '''Test softmax to labels conversion'''

    def test_output_shape(self):
        h, w = 100, 150
        softmax = np.random.rand(h, w, 3)
        softmax = softmax / softmax.sum(axis=-1, keepdims=True)
        labels = self.softmax_to_labels(softmax)
        self.assertEqual(labels.shape, (h, w))
        self.assertEqual(labels.dtype, np.uint8)

    def test_class_exclusivity(self):
        h, w = 50, 50
        softmax = np.zeros((h, w, 3), dtype=np.float32)
        softmax[:20, :20, 0] = 1.0
        softmax[20:40, 20:40, 1] = 1.0
        softmax[40:, 40:, 2] = 1.0
        labels = self.softmax_to_labels(softmax)
        self.assertTrue(np.all(labels[:20, :20] == 0))
        self.assertTrue(np.all(labels[20:40, 20:40] == 1))
        self.assertTrue(np.all(labels[40:, 40:] == 2))

    def test_valid_label_values(self):
        h, w = 100, 100
        softmax = np.random.rand(h, w, 3)
        softmax = softmax / softmax.sum(axis=-1, keepdims=True)
        labels = self.softmax_to_labels(softmax)
        unique_values = np.unique(labels)
        for v in unique_values:
            self.assertIn(v, [0, 1, 2])

    def test_each_pixel_single_class(self):
        h, w = 30, 30
        softmax = np.random.rand(h, w, 3)
        softmax = softmax / softmax.sum(axis=-1, keepdims=True)
        labels = self.softmax_to_labels(softmax)
        for i in range(h):
            for j in range(w):
                max_class = np.argmax(softmax[i, j])
                self.assertEqual(labels[i, j], max_class)


class TestSoftmaxToOnehot(TestSegmentationPostprocess):
    '''Test softmax to onehot conversion'''

    def test_output_shape(self):
        h, w = 100, 150
        softmax = np.random.rand(h, w, 3)
        softmax = softmax / softmax.sum(axis=-1, keepdims=True)
        onehot = self.softmax_to_onehot(softmax)
        self.assertEqual(onehot.shape, (h, w, 3))
        self.assertEqual(onehot.dtype, np.uint8)

    def test_output_values(self):
        h, w = 50, 50
        softmax = np.zeros((h, w, 3), dtype=np.float32)
        softmax[..., 0] = 0.6
        softmax[..., 1] = 0.3
        softmax[..., 2] = 0.1
        onehot = self.softmax_to_onehot(softmax, threshold=0.5)
        self.assertTrue(np.all(onehot[..., 0] == 255))
        self.assertTrue(np.all(onehot[..., 1] == 0))
        self.assertTrue(np.all(onehot[..., 2] == 0))

    def test_threshold_effect(self):
        h, w = 50, 50
        softmax = np.full((h, w, 3), 0.4, dtype=np.float32)
        onehot_low = self.softmax_to_onehot(softmax, threshold=0.3)
        onehot_high = self.softmax_to_onehot(softmax, threshold=0.5)
        self.assertTrue(np.all(onehot_low == 255))
        self.assertTrue(np.all(onehot_high == 0))


class TestSoftmaxToRgb(TestSegmentationPostprocess):
    '''Test softmax to RGB conversion'''

    def test_output_shape(self):
        h, w = 100, 150
        softmax = np.random.rand(h, w, 3)
        softmax = softmax / softmax.sum(axis=-1, keepdims=True)
        rgb = self.softmax_to_rgb(softmax)
        self.assertEqual(rgb.shape, (h, w, 3))
        self.assertEqual(rgb.dtype, np.uint8)

    def test_channel_order(self):
        h, w = 10, 10
        softmax = np.zeros((h, w, 3), dtype=np.float32)
        softmax[..., 0] = 1.0
        rgb = self.softmax_to_rgb(softmax)
        onehot = self.softmax_to_onehot(softmax)
        self.assertTrue(np.all(rgb[..., ::-1] == onehot))


class TestLabelsToRgb(TestSegmentationPostprocess):
    '''Test labels to RGB conversion'''

    def test_output_shape(self):
        h, w = 100, 150
        labels = np.random.randint(0, 3, (h, w), dtype=np.uint8)
        rgb = self.labels_to_rgb(labels)
        self.assertEqual(rgb.shape, (h, w, 3))
        self.assertEqual(rgb.dtype, np.uint8)

    def test_color_mapping(self):
        h, w = 10, 10
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[:3, :] = 0
        labels[3:6, :] = 1
        labels[6:, :] = 2
        rgb = self.labels_to_rgb(labels)
        self.assertTrue(np.all(rgb[:3, :] == self.CLASS_COLORS[0]))
        self.assertTrue(np.all(rgb[3:6, :] == self.CLASS_COLORS[1]))
        self.assertTrue(np.all(rgb[6:, :] == self.CLASS_COLORS[2]))


class TestComputeClassStatistics(TestSegmentationPostprocess):
    '''Test class statistics computation'''

    def test_pixel_counts(self):
        h, w = 100, 100
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[:30, :] = 0
        labels[30:70, :] = 1
        labels[70:, :] = 2
        stats = self.compute_class_statistics(labels)
        self.assertEqual(stats['background']['pixel_count'], 30 * 100)
        self.assertEqual(stats['body']['pixel_count'], 40 * 100)
        self.assertEqual(stats['wound']['pixel_count'], 30 * 100)

    def test_area_ratio(self):
        h, w = 100, 100
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[:50, :] = 0
        labels[50:, :] = 1
        stats = self.compute_class_statistics(labels)
        self.assertAlmostEqual(stats['background']['area_ratio'], 0.5, places=5)
        self.assertAlmostEqual(stats['body']['area_ratio'], 0.5, places=5)
        self.assertAlmostEqual(stats['wound']['area_ratio'], 0.0, places=5)

    def test_empty_wound(self):
        h, w = 50, 50
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[:, :] = 1
        stats = self.compute_class_statistics(labels)
        self.assertEqual(stats['wound']['pixel_count'], 0)
        self.assertEqual(stats['wound']['area_ratio'], 0.0)


class TestComputeWoundBbox(TestSegmentationPostprocess):
    '''Test wound bounding box computation'''

    def test_wound_detected(self):
        h, w = 100, 100
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[20:60, 30:70] = 2
        bbox = self.compute_wound_bbox(labels)
        self.assertIsNotNone(bbox)
        self.assertEqual(bbox['x_min'], 30)
        self.assertEqual(bbox['y_min'], 20)
        self.assertEqual(bbox['x_max'], 70)
        self.assertEqual(bbox['y_max'], 60)
        self.assertEqual(bbox['width'], 40)
        self.assertEqual(bbox['height'], 40)

    def test_no_wound(self):
        h, w = 100, 100
        labels = np.zeros((h, w), dtype=np.uint8)
        bbox = self.compute_wound_bbox(labels)
        self.assertIsNone(bbox)

    def test_multiple_wound_regions(self):
        h, w = 100, 100
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[10:30, 10:30] = 2
        labels[60:80, 60:80] = 2
        bbox = self.compute_wound_bbox(labels)
        self.assertIsNotNone(bbox)
        self.assertEqual(bbox['x_min'], 10)
        self.assertEqual(bbox['y_min'], 10)
        self.assertEqual(bbox['x_max'], 80)
        self.assertEqual(bbox['y_max'], 80)


class TestComputeWoundConfidence(TestSegmentationPostprocess):
    '''Test wound confidence computation'''

    def test_wound_confidence(self):
        h, w = 50, 50
        softmax = np.zeros((h, w, 3), dtype=np.float32)
        softmax[..., 2] = 0.8
        softmax[..., 0] = 0.1
        softmax[..., 1] = 0.1
        labels = np.full((h, w), 2, dtype=np.uint8)
        confidence = self.compute_wound_confidence(softmax, labels)
        self.assertIsNotNone(confidence)
        self.assertAlmostEqual(confidence, 0.8, places=5)

    def test_no_wound_confidence(self):
        h, w = 50, 50
        softmax = np.random.rand(h, w, 3)
        softmax = softmax / softmax.sum(axis=-1, keepdims=True)
        labels = np.zeros((h, w), dtype=np.uint8)
        confidence = self.compute_wound_confidence(softmax, labels)
        self.assertIsNone(confidence)

    def test_partial_wound_confidence(self):
        h, w = 100, 100
        softmax = np.full((h, w, 3), 0.1, dtype=np.float32)
        softmax[25:75, 25:75, 2] = 0.9
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[25:75, 25:75] = 2
        confidence = self.compute_wound_confidence(softmax, labels)
        self.assertIsNotNone(confidence)
        self.assertAlmostEqual(confidence, 0.9, places=5)


class TestGenerateSegmentationReport(TestSegmentationPostprocess):
    '''Test full report generation'''

    def test_report_structure(self):
        h, w = 100, 100
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[:30, :] = 0
        labels[30:70, :] = 1
        labels[70:, :] = 2
        report = self.generate_segmentation_report(labels)
        self.assertIn('class_statistics', report)
        self.assertIn('wound_detected', report)
        self.assertIn('wound_bbox', report)
        self.assertIn('wound_confidence', report)
        self.assertIn('image_size', report)
        self.assertIn('total_pixels', report)

    def test_report_with_softmax(self):
        h, w = 50, 50
        softmax = np.random.rand(h, w, 3)
        softmax = softmax / softmax.sum(axis=-1, keepdims=True)
        labels = self.softmax_to_labels(softmax)
        report = self.generate_segmentation_report(labels, softmax_probs=softmax)
        if report['wound_detected']:
            self.assertIsNotNone(report['wound_confidence'])
        else:
            self.assertIsNone(report['wound_confidence'])

    def test_report_without_softmax(self):
        h, w = 50, 50
        labels = np.random.randint(0, 3, (h, w), dtype=np.uint8)
        report = self.generate_segmentation_report(labels)
        self.assertIsNone(report['wound_confidence'])

    def test_report_json_serializable(self):
        h, w = 50, 50
        labels = np.random.randint(0, 3, (h, w), dtype=np.uint8)
        softmax = np.random.rand(h, w, 3)
        softmax = softmax / softmax.sum(axis=-1, keepdims=True)
        report = self.generate_segmentation_report(labels, softmax_probs=softmax)
        try:
            json_str = json.dumps(report)
            loaded = json.loads(json_str)
            self.assertIsInstance(loaded, dict)
        except (TypeError, ValueError) as e:
            self.fail(f"Report is not JSON serializable: {e}")

    def test_report_empty_wound(self):
        h, w = 100, 100
        labels = np.zeros((h, w), dtype=np.uint8)
        labels[:, :] = 1
        report = self.generate_segmentation_report(labels)
        self.assertFalse(report['wound_detected'])
        self.assertIsNone(report['wound_bbox'])
        self.assertIsNone(report['wound_confidence'])

    def test_report_image_size(self):
        h, w = 100, 150
        labels = np.zeros((h, w), dtype=np.uint8)
        report = self.generate_segmentation_report(labels, image_size=(200, 300))
        self.assertEqual(report['image_size']['width'], 200)
        self.assertEqual(report['image_size']['height'], 300)


if __name__ == '__main__':
    unittest.main(verbosity=2)
