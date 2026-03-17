"""
Inference pipeline for YOLOv4 face detection on Yale dataset.

Wraps the Tianxiaomo do_detect() function with:
- Model loading from checkpoint
- Grayscale-to-BGR conversion for PGM images
- NMS post-processing with configurable IoU threshold
- Normalized-to-absolute coordinate conversion

Exports:
    load_model_for_inference: Load trained YOLOv4 checkpoint
    run_inference: Run detection on a single image
    run_inference_batch: Run detection on multiple images
    apply_nms: Apply non-maximum suppression to detections
"""

import sys
import types
import argparse
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

# Shim for imghdr (removed in Python 3.13) required by Tianxiaomo framework
if "imghdr" not in sys.modules:
    _imghdr_shim = types.ModuleType("imghdr")
    _imghdr_shim.what = lambda *args, **kwargs: None
    sys.modules["imghdr"] = _imghdr_shim

# Add Tianxiaomo framework to path for model and detection imports
_FRAMEWORK_DIR = str(Path(__file__).parent.parent / "pytorch-YOLOv4")
if _FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, _FRAMEWORK_DIR)

from tool.torch_utils import do_detect  # noqa: E402
from models import Yolov4  # noqa: E402


def _compute_iou(box_a, box_b):
    """Compute IoU between two bounding boxes in [x1, y1, x2, y2] format.

    Args:
        box_a: First bounding box [x1, y1, x2, y2].
        box_b: Second bounding box [x1, y1, x2, y2].

    Returns:
        IoU value as float.
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def apply_nms(detections, iou_threshold=0.45):
    """Apply non-maximum suppression to a list of detection dicts.

    Sorts detections by confidence (descending), then iteratively removes
    detections that overlap with a higher-confidence detection above the
    IoU threshold.

    Args:
        detections: List of detection dicts with keys "bbox", "confidence",
                    "class_id". bbox format: [x1, y1, x2, y2].
        iou_threshold: IoU threshold above which lower-confidence detections
                       are suppressed. Default 0.45.

    Returns:
        Filtered list of detection dicts after NMS.
    """
    if not detections:
        return []

    # Sort by confidence descending (create new sorted list, no mutation)
    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)

    keep = []
    for det in sorted_dets:
        should_keep = True
        for kept in keep:
            iou = _compute_iou(det["bbox"], kept["bbox"])
            if iou > iou_threshold:
                should_keep = False
                break
        if should_keep:
            keep.append(det)

    return keep


def load_model_for_inference(checkpoint_path, num_classes=1, device="cuda"):
    """Load a trained YOLOv4 model from a checkpoint file.

    Handles both full checkpoint dicts (with 'model_state_dict' key)
    and raw state_dict files.

    Args:
        checkpoint_path: Path to the checkpoint .pth file.
        num_classes: Number of detection classes. Default 1 (face).
        device: Device string ('cuda' or 'cpu'). Default 'cuda'.

    Returns:
        Yolov4 model in mode on the specified device.

    Raises:
        FileNotFoundError: If checkpoint_path does not exist.
        RuntimeError: If checkpoint cannot be loaded or state dict is invalid.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = Yolov4(yolov4conv137weight=None, n_classes=num_classes, inference=True)

    try:
        checkpoint = torch.load(str(checkpoint_path), map_location=device)
    except Exception as exc:
        raise RuntimeError(f"Failed to load checkpoint: {exc}") from exc

    # Handle full checkpoint dict vs raw state_dict
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    try:
        model.load_state_dict(state_dict)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model state dict: {exc}") from exc

    model.to(device)
    model.eval()

    return model


def run_inference(model, image_path, conf_thresh=0.25, nms_thresh=0.45,
                  image_size=416, use_cuda=True):
    """Run YOLOv4 detection on a single image.

    Reads the image, converts grayscale to BGR if needed, resizes to
    model input size, runs detection via do_detect(), and converts
    normalized coordinates to absolute pixel coordinates.

    Args:
        model: Yolov4 model in mode.
        image_path: Path to the image file.
        conf_thresh: Confidence threshold for filtering. Default 0.25.
        nms_thresh: NMS IoU threshold passed to do_detect. Default 0.45.
        image_size: Model input resolution (square). Default 416.
        use_cuda: Whether to use GPU acceleration. Default True.

    Returns:
        List of detection dicts: [{"bbox": [x1,y1,x2,y2], "confidence": float,
        "class_id": int}]. bbox coordinates are absolute pixels in the
        original image dimensions.

    Raises:
        FileNotFoundError: If image_path does not exist.
    """
    image_path = str(image_path)
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Read image
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    # Handle grayscale images (1-channel -> 3-channel)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    original_h, original_w = img.shape[:2]

    # Resize to model input size and convert BGR -> RGB
    sized = cv2.resize(img, (image_size, image_size))
    sized = cv2.cvtColor(sized, cv2.COLOR_BGR2RGB)

    # Run detection through Tianxiaomo framework
    raw_detections = do_detect(model, sized, conf_thresh, nms_thresh, use_cuda)

    # Convert Tianxiaomo output format to detection dicts
    # raw_detections is a list of lists per batch image
    # Each detection: [x1_norm, y1_norm, x2_norm, y2_norm, obj_conf, cls_conf, cls_id]
    results = []
    if raw_detections and len(raw_detections) > 0:
        batch_dets = raw_detections[0]  # First (only) batch image
        for det in batch_dets:
            x1_norm, y1_norm, x2_norm, y2_norm = det[0], det[1], det[2], det[3]
            obj_conf = det[4]
            cls_conf = det[5]
            cls_id = det[6]

            # Convert normalized coords to absolute pixel coords
            x1 = float(x1_norm * original_w)
            y1 = float(y1_norm * original_h)
            x2 = float(x2_norm * original_w)
            y2 = float(y2_norm * original_h)

            confidence = float(obj_conf * cls_conf)

            results.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence,
                "class_id": int(cls_id),
            })

    return results


def run_inference_batch(model, image_paths, conf_thresh=0.25, nms_thresh=0.45,
                        image_size=416, use_cuda=True):
    """Run YOLOv4 detection on multiple images sequentially.

    Processes one image at a time to avoid GPU OOM on large batches.

    Args:
        model: Yolov4 model in mode.
        image_paths: List of image file paths.
        conf_thresh: Confidence threshold for filtering. Default 0.25.
        nms_thresh: NMS IoU threshold. Default 0.45.
        image_size: Model input resolution (square). Default 416.
        use_cuda: Whether to use GPU acceleration. Default True.

    Returns:
        Dict mapping image_path (str) to list of detection dicts.
    """
    results = {}
    for image_path in image_paths:
        detections = run_inference(
            model, image_path,
            conf_thresh=conf_thresh,
            nms_thresh=nms_thresh,
            image_size=image_size,
            use_cuda=use_cuda,
        )
        results[str(image_path)] = detections

    return results


def _parse_args(argv=None):
    """Parse CLI arguments for standalone inference.

    Args:
        argv: Optional argument list for testing. Defaults to sys.argv.

    Returns:
        Parsed argparse.Namespace.
    """
    parser = argparse.ArgumentParser(
        description="Run YOLOv4 face detection inference on images."
    )
    parser.add_argument(
        "--checkpoint", required=True,
        help="Path to trained model checkpoint (.pth)"
    )
    parser.add_argument(
        "--images", required=True,
        help="Glob pattern for input images (e.g., 'data/test/*.png')"
    )
    parser.add_argument(
        "--conf-thresh", type=float, default=0.25,
        help="Confidence threshold (default: 0.25)"
    )
    parser.add_argument(
        "--nms-thresh", type=float, default=0.45,
        help="NMS IoU threshold (default: 0.45)"
    )
    parser.add_argument(
        "--image-size", type=int, default=416,
        help="Model input size (default: 416)"
    )
    parser.add_argument(
        "--output-dir", type=Optional[str], default=None,
        help="Directory to save detection results as JSON"
    )
    parser.add_argument(
        "--device", default="cuda",
        help="Device to use: 'cuda' or 'cpu' (default: cuda)"
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    import glob
    import json

    args = _parse_args()

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"

    print(f"Loading model from {args.checkpoint}...")
    model = load_model_for_inference(args.checkpoint, device=device)

    image_paths = sorted(glob.glob(args.images))
    if not image_paths:
        print(f"No images found matching pattern: {args.images}")
        sys.exit(1)

    print(f"Running inference on {len(image_paths)} images...")
    all_results = run_inference_batch(
        model, image_paths,
        conf_thresh=args.conf_thresh,
        nms_thresh=args.nms_thresh,
        image_size=args.image_size,
        use_cuda=use_cuda,
    )

    # Print summary
    total_detections = sum(len(dets) for dets in all_results.values())
    print(f"Total detections: {total_detections}")

    for img_path, dets in all_results.items():
        print(f"  {Path(img_path).name}: {len(dets)} detections")

    # Save results if output directory specified
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "inference_results.json"

        # Convert results for JSON serialization
        serializable = {
            k: [
                {
                    "bbox": d["bbox"],
                    "confidence": d["confidence"],
                    "class_id": d["class_id"],
                }
                for d in v
            ]
            for k, v in all_results.items()
        }

        with open(output_file, "w") as f:
            json.dump(serializable, f, indent=2)
        print(f"Results saved to {output_file}")
