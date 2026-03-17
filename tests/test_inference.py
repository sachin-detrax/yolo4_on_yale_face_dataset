"""
Tests for inference pipeline (INF-01, INF-02).

Tests cover:
- INF-01: Run inference on test images with detection dict output
- INF-02: NMS with configurable IoU threshold (default 0.45)

All model-dependent tests mock do_detect() to avoid requiring actual weights.
"""

import pytest
import numpy as np
import os
import tempfile
import cv2
from unittest.mock import patch, MagicMock


# INF-01: Run inference on test images


def test_run_inference_returns_detections(sample_image_path):
    """Inference on a single image returns list of detection dicts."""
    from scripts.run_inference import run_inference

    mock_model = MagicMock()

    # do_detect returns list of lists per batch image
    # Each detection: [x1_norm, y1_norm, x2_norm, y2_norm, obj_conf, cls_conf, cls_id]
    mock_detections = [[
        [0.2, 0.2, 0.5, 0.5, 0.9, 0.85, 0],
    ]]

    with patch("scripts.run_inference.do_detect", return_value=mock_detections):
        results = run_inference(
            mock_model, sample_image_path,
            conf_thresh=0.25, nms_thresh=0.45, image_size=416, use_cuda=False
        )

    assert isinstance(results, list)
    assert len(results) > 0
    assert isinstance(results[0], dict)


def test_run_inference_detection_format(sample_image_path):
    """Each detection has bbox (4 floats, absolute pixels), confidence (float), class_id (int)."""
    from scripts.run_inference import run_inference

    mock_model = MagicMock()
    mock_detections = [[
        [0.1, 0.2, 0.5, 0.6, 0.95, 0.90, 0],
    ]]

    with patch("scripts.run_inference.do_detect", return_value=mock_detections):
        results = run_inference(
            mock_model, sample_image_path,
            conf_thresh=0.25, nms_thresh=0.45, image_size=416, use_cuda=False
        )

    detection = results[0]
    assert "bbox" in detection
    assert "confidence" in detection
    assert "class_id" in detection

    bbox = detection["bbox"]
    assert len(bbox) == 4
    assert all(isinstance(coord, float) for coord in bbox)

    # Verify coordinates are absolute pixels (not normalized)
    # Image is 416x416, so coords should be > 1.0
    assert any(coord > 1.0 for coord in bbox)

    assert isinstance(detection["confidence"], float)
    assert 0.0 <= detection["confidence"] <= 1.0
    assert isinstance(detection["class_id"], int)


def test_run_inference_handles_grayscale():
    """Grayscale PGM images are converted to 3-channel before inference."""
    from scripts.run_inference import run_inference

    mock_model = MagicMock()
    mock_detections = [[
        [0.2, 0.2, 0.5, 0.5, 0.9, 0.85, 0],
    ]]

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a grayscale image (1-channel)
        gray_image = np.random.randint(0, 256, (200, 300), dtype=np.uint8)
        gray_path = os.path.join(tmpdir, "grayscale.pgm")
        cv2.imwrite(gray_path, gray_image)

        with patch("scripts.run_inference.do_detect", return_value=mock_detections):
            results = run_inference(
                mock_model, gray_path,
                conf_thresh=0.25, nms_thresh=0.45, image_size=416, use_cuda=False
            )

    assert isinstance(results, list)
    assert len(results) > 0


# INF-02: NMS with IoU threshold 0.45


def test_nms_removes_duplicates(sample_detections):
    """NMS with IoU 0.45 removes overlapping lower-confidence detections."""
    from scripts.run_inference import apply_nms

    # sample_detections has overlapping boxes:
    # box0: [100,100,200,200] conf=0.95
    # box1: [110,105,210,205] conf=0.40  (overlaps box0 heavily)
    filtered = apply_nms(sample_detections, iou_threshold=0.45)

    # The high-confidence box should survive, the overlapping low-confidence one removed
    confidences = [d["confidence"] for d in filtered]
    assert 0.95 in confidences
    assert 0.40 not in confidences
    assert len(filtered) < len(sample_detections)


def test_nms_preserves_non_overlapping(sample_detections):
    """NMS preserves detections that don't overlap above threshold."""
    from scripts.run_inference import apply_nms

    # Non-overlapping detections should all survive
    non_overlapping = [
        {"bbox": [0, 0, 50, 50], "confidence": 0.9, "class_id": 0},
        {"bbox": [200, 200, 250, 250], "confidence": 0.8, "class_id": 0},
        {"bbox": [400, 400, 450, 450], "confidence": 0.7, "class_id": 0},
    ]

    filtered = apply_nms(non_overlapping, iou_threshold=0.45)
    assert len(filtered) == 3


def test_nms_configurable_threshold():
    """NMS threshold is configurable: 0.1 removes more, 0.9 removes less."""
    from scripts.run_inference import apply_nms

    # Create partially overlapping detections
    detections = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        {"bbox": [130, 130, 230, 230], "confidence": 0.80, "class_id": 0},
    ]

    # Strict threshold (0.1) should remove more (any slight overlap triggers removal)
    strict_result = apply_nms(detections, iou_threshold=0.1)
    # Loose threshold (0.9) should keep more (only near-identical boxes removed)
    loose_result = apply_nms(detections, iou_threshold=0.9)

    assert len(strict_result) <= len(loose_result)
