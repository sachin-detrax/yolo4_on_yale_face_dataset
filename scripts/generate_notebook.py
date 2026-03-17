"""Generate YOLOv4 Face Detection Colab notebook.

Creates a structured Jupyter notebook with environment verification,
Google Drive mounting, dependency installation, and working code cells
for each project phase. The notebook is validated against the nbformat
schema before writing.

Usage:
    python -m scripts.generate_notebook
"""

import os
import nbformat

NOTEBOOK_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "notebooks")
NOTEBOOK_PATH = os.path.join(NOTEBOOK_DIR, "YOLOv4_Face_Detection_Yale.ipynb")


def _create_metadata():
    """Build notebook-level metadata with Colab GPU settings."""
    return {
        "colab": {
            "provenance": [],
            "gpuType": "T4",
        },
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
        },
        "language_info": {
            "name": "python",
        },
        "accelerator": "GPU",
    }


def _create_setup_cells():
    """Build setup cells: title, env check, Drive mount, deps, repo clone."""
    cells = []

    # Cell: Title and overview with table of contents and prerequisites
    cells.append(nbformat.v4.new_markdown_cell(
        "# YOLOv4 Face Detection on Yale Dataset\n"
        "\n"
        "This notebook demonstrates **single-class face detection** using "
        "YOLOv4 with transfer learning from COCO pre-trained weights. "
        "It is designed as a complete, self-contained tutorial for COOP "
        "training candidates to understand, run, and learn from.\n"
        "\n"
        "## Project Overview\n"
        "\n"
        "We train a YOLOv4 object detection model to locate human faces in "
        "images from the **Yale Face Dataset** (165 grayscale images, 15 subjects, "
        "11 conditions per subject including lighting, expression, and glasses). "
        "Because the dataset is small, we use **K-Fold cross-validation** with "
        "subject-level splitting to produce robust, unbiased performance estimates.\n"
        "\n"
        "## Table of Contents\n"
        "\n"
        "1. **Setup & Configuration** -- Environment check, Drive mount, dependencies\n"
        "2. **Dataset Preparation** -- YOLO conversion, custom anchors, K-Fold splits\n"
        "3. **Model Architecture** -- YOLOv4 with CSPDarknet53, PANet, detection head\n"
        "4. **Training** -- Transfer learning with CIoU loss, checkpointing, early stopping\n"
        "5. **Evaluation** -- Precision, Recall, F1, mAP@0.5, AUC, confusion matrix\n"
        "6. **Inference & Visualization** -- Detections, loss curves, PR/ROC curves\n"
        "\n"
        "## Prerequisites\n"
        "\n"
        "- **Google Colab with GPU runtime** (Runtime > Change runtime type > GPU)\n"
        "- Basic knowledge of Python and PyTorch\n"
        "- Familiarity with object detection concepts (bounding boxes, IoU) is helpful but not required\n"
        "\n"
        "## Expected Runtime\n"
        "\n"
        "- **Full training (100 epochs, 5 folds):** ~2-4 hours on a T4 GPU\n"
        "- **Single fold training:** ~30-45 minutes\n"
        "- Checkpoints are saved to Google Drive every 10 epochs to survive session timeouts\n"
    ))

    # Cell: Environment verification (COL-04)
    # Checks GPU availability early so users know if runtime needs changing
    cells.append(nbformat.v4.new_code_cell(
        '# Verify the runtime environment before proceeding.\n'
        '# A GPU is strongly recommended -- training on CPU would take 10x longer.\n'
        'import sys\n'
        'import torch\n'
        'import numpy as np\n'
        '\n'
        'print(f"Python version: {sys.version}")\n'
        'print(f"PyTorch version: {torch.__version__}")\n'
        'print(f"NumPy version: {np.__version__}")\n'
        '\n'
        '# CUDA check: YOLOv4 training requires GPU acceleration\n'
        'cuda_available = torch.cuda.is_available()\n'
        'print(f"CUDA available: {cuda_available}")\n'
        '\n'
        'if cuda_available:\n'
        '    gpu_name = torch.cuda.get_device_name(0)\n'
        '    gpu_memory = torch.cuda.get_device_properties(0).total_mem / 1e9\n'
        '    print(f"GPU: {gpu_name}")\n'
        '    print(f"GPU Memory: {gpu_memory:.1f} GB")\n'
        'else:\n'
        '    print("WARNING: No GPU detected. Training will be significantly slower.")\n'
        '    print("Go to Runtime > Change runtime type > GPU")\n'
        '\n'
        'try:\n'
        '    import cv2\n'
        '    print(f"OpenCV version: {cv2.__version__}")\n'
        'except ImportError:\n'
        '    print("OpenCV not installed yet -- will be available after dependency install")\n'
    ))

    # Cell: Setup & Configuration section header
    cells.append(nbformat.v4.new_markdown_cell(
        "## 1. Setup & Configuration\n"
        "\n"
        "This section prepares the Colab environment:\n"
        "\n"
        "1. **Google Drive mount** -- Saves checkpoints and results to Drive so "
        "they persist across Colab session restarts (free tier has a 12-hour limit "
        "and 90-minute inactivity timeout)\n"
        "2. **Dependency installation** -- Installs `easydict` (config format for "
        "Tianxiaomo framework) and `pycocotools` (COCO evaluation metrics)\n"
        "3. **Repository clone** -- Clones the project repo containing all scripts "
        "organized by phase\n"
    ))

    # Cell: Google Drive mount (COL-02)
    cells.append(nbformat.v4.new_code_cell(
        'import os\n'
        '\n'
        '# Mount Google Drive so checkpoints survive Colab session timeouts.\n'
        '# Without this, all training progress would be lost on disconnect.\n'
        'IN_COLAB = False\n'
        'try:\n'
        '    from google.colab import drive\n'
        '    drive.mount("/content/drive")\n'
        '    DRIVE_ROOT = "/content/drive/MyDrive/yolov4_face_detection"\n'
        '    IN_COLAB = True\n'
        '    print("Running in Google Colab -- Drive mounted successfully")\n'
        'except ImportError:\n'
        '    # Graceful fallback for local development/testing\n'
        '    DRIVE_ROOT = os.path.join(os.getcwd(), "drive_fallback")\n'
        '    print(f"Not in Colab -- using local fallback: {DRIVE_ROOT}")\n'
        '\n'
        '# Separate directories for checkpoints (model weights) and results (metrics, plots)\n'
        'CHECKPOINT_DIR = os.path.join(DRIVE_ROOT, "checkpoints")\n'
        'RESULTS_DIR = os.path.join(DRIVE_ROOT, "results")\n'
        '\n'
        'os.makedirs(CHECKPOINT_DIR, exist_ok=True)\n'
        'os.makedirs(RESULTS_DIR, exist_ok=True)\n'
        'print(f"Checkpoint dir: {CHECKPOINT_DIR}")\n'
        'print(f"Results dir: {RESULTS_DIR}")\n'
    ))

    # Cell: Install dependencies -- easydict (config), pycocotools (metrics), gdown (weights)
    cells.append(nbformat.v4.new_code_cell(
        '# Install dependencies not pre-installed in Colab:\n'
        '# - easydict: config format used by Tianxiaomo/pytorch-YOLOv4 framework\n'
        '# - pycocotools: COCO evaluation metrics (mAP calculation)\n'
        '# - gdown: download large files from Google Drive (pre-trained weights)\n'
        '!pip install -q easydict pycocotools gdown'
    ))

    # Cell: imghdr compatibility shim (CRITICAL for Python 3.13+)
    cells.append(nbformat.v4.new_code_cell(
        'import sys\n'
        'import types\n'
        '\n'
        '# Shim for imghdr (removed in Python 3.13) required by Tianxiaomo framework\n'
        'if "imghdr" not in sys.modules:\n'
        '    _imghdr_shim = types.ModuleType("imghdr")\n'
        '    _imghdr_shim.what = lambda *args, **kwargs: None\n'
        '    sys.modules["imghdr"] = _imghdr_shim\n'
        '    print("Applied imghdr compatibility shim (Python 3.13+)")\n'
        'else:\n'
        '    print("imghdr module available natively")\n'
    ))

    # Cell: Clone repo and setup paths
    cells.append(nbformat.v4.new_code_cell(
        'import os\n'
        'import sys\n'
        '\n'
        '%matplotlib inline\n'
        '\n'
        'REPO_URL = "https://github.com/schhatbar/yolov4_imp_on_yale_dataset.git"\n'
        'REPO_DIR = "yolov4_imp_on_yale_dataset"\n'
        '\n'
        'if not os.path.exists(REPO_DIR):\n'
        '    !git clone {REPO_URL}\n'
        '    print(f"Cloned repository to {REPO_DIR}")\n'
        'else:\n'
        '    print(f"Repository already exists at {REPO_DIR}")\n'
        '\n'
        'os.chdir(REPO_DIR)\n'
        '\n'
        'PROJECT_ROOT = os.getcwd()\n'
        'if PROJECT_ROOT not in sys.path:\n'
        '    sys.path.insert(0, PROJECT_ROOT)\n'
        '    print(f"Added {PROJECT_ROOT} to sys.path")\n'
        '\n'
        'print(f"Working directory: {PROJECT_ROOT}")\n'
    ))

    return cells


def _create_phase1_cells():
    """Build Phase 1: Dataset Preparation code cells."""
    cells = []

    # Section header with educational content about the dataset and YOLO format
    cells.append(nbformat.v4.new_markdown_cell(
        "## 2. Dataset Preparation\n"
        "\n"
        "### About the Yale Face Dataset\n"
        "\n"
        "The **Yale Face Dataset** contains **165 grayscale images** of **15 subjects**, "
        "each photographed under **11 different conditions**:\n"
        "- **Lighting variations:** center-light, left-light, right-light\n"
        "- **Expressions:** happy, sad, surprised, sleepy, wink\n"
        "- **Accessories:** with/without glasses\n"
        "- **Baseline:** normal condition\n"
        "\n"
        "This is a deliberately small dataset, which makes it ideal for demonstrating "
        "transfer learning (leveraging features learned on large datasets like COCO).\n"
        "\n"
        "### YOLO Annotation Format\n"
        "\n"
        "YOLO expects one `.txt` label file per image with bounding boxes in the format:\n"
        "\n"
        "```\n"
        "class_id center_x center_y width height\n"
        "```\n"
        "\n"
        "All coordinates are **normalized to [0, 1]** relative to image dimensions. "
        "For our single-class problem, `class_id` is always `0` (face).\n"
        "\n"
        "### Why Custom Anchor Boxes?\n"
        "\n"
        "YOLOv4 uses anchor boxes as starting templates for bounding box predictions. "
        "The default COCO anchors were designed for 80 diverse object classes of varying "
        "sizes and aspect ratios. **Faces have a specific, narrow range of aspect ratios** "
        "(roughly square), so k-means clustering on our dataset's bounding boxes produces "
        "anchors better matched to face dimensions, improving convergence speed.\n"
        "\n"
        "### Why K-Fold Cross-Validation?\n"
        "\n"
        "With only 165 images, a single train/val split is unreliable -- results depend "
        "heavily on which images end up in validation. **K-Fold (K=5)** trains 5 separate "
        "models, each using a different 20% of data for validation. We use **subject-level "
        "splitting** (all 11 images of a subject stay in the same fold) to prevent data "
        "leakage -- if the same person appeared in both train and val, the model would "
        "memorize faces rather than learning general face features.\n"
        "\n"
        "### Data Flow\n"
        "\n"
        "```\n"
        "PGM images --> YOLO labels (.txt) --> K-Fold splits (JSON) --> data.yaml config\n"
        "```\n"
    ))

    # Cell: Convert Yale dataset to YOLO format
    cells.append(nbformat.v4.new_code_cell(
        '# Convert Yale PGM images to YOLO-format labels.\n'
        '# Each image gets a .txt file with normalized bounding box coordinates.\n'
        'try:\n'
        '    from scripts.convert_yale_to_yolo import convert_yale_to_yolo\n'
        '\n'
        '    yale_dir = os.path.join(PROJECT_ROOT, "yale_face_dataset")\n'
        '    output_dir = os.path.join(PROJECT_ROOT, "yale_face_dataset_yolo")\n'
        '\n'
        '    if os.path.exists(yale_dir):\n'
        '        stats = convert_yale_to_yolo(yale_dir, output_dir)\n'
        '        print("Dataset conversion complete!")\n'
        '        print(f"  Images processed: {stats.get(\'images_processed\', \'N/A\')}")\n'
        '        print(f"  Labels created: {stats.get(\'labels_created\', \'N/A\')}")\n'
        '        print(f"  Output directory: {output_dir}")\n'
        '    else:\n'
        '        print(f"Yale dataset not found at {yale_dir}")\n'
        '        print("Please download the Yale Face Dataset first.")\n'
        'except Exception as e:\n'
        '    print(f"Dataset conversion error: {e}")\n'
    ))

    # Cell: Generate custom anchors
    cells.append(nbformat.v4.new_code_cell(
        '# Generate custom anchor boxes using k-means clustering on face bounding boxes.\n'
        '# 9 anchors are produced (3 per detection scale: small, medium, large).\n'
        'try:\n'
        '    from scripts.generate_anchors import generate_anchors\n'
        '\n'
        '    labels_dir = os.path.join(output_dir, "labels", "train")\n'
        '    anchors_path = os.path.join(output_dir, "anchors.txt")\n'
        '\n'
        '    if os.path.exists(labels_dir):\n'
        '        anchors = generate_anchors(\n'
        '            labels_dir=labels_dir,\n'
        '            n_anchors=9,\n'
        '            output_path=anchors_path\n'
        '        )\n'
        '        print("Custom anchor boxes generated!")\n'
        '        print(f"  Number of anchors: {len(anchors)}")\n'
        '        print(f"  Anchors (w, h): {anchors}")\n'
        '        print(f"  Saved to: {anchors_path}")\n'
        '    else:\n'
        '        print(f"Labels directory not found: {labels_dir}")\n'
        '        print("Run dataset conversion first.")\n'
        'except Exception as e:\n'
        '    print(f"Anchor generation error: {e}")\n'
    ))

    # Cell: Create K-Fold splits
    cells.append(nbformat.v4.new_code_cell(
        '# Create K-Fold splits with subject-level grouping.\n'
        '# GroupKFold ensures all images of a subject stay in the same fold,\n'
        '# preventing data leakage that would inflate validation scores.\n'
        'try:\n'
        '    from scripts.create_kfold_splits import create_kfold_splits\n'
        '\n'
        '    data_dir = output_dir\n'
        '    splits = create_kfold_splits(data_dir=data_dir, k=5)\n'
        '\n'
        '    print("K-Fold splits created!")\n'
        '    print(f"  Number of folds: {len(splits.get(\'folds\', []))}")\n'
        '    for fold_idx, fold in enumerate(splits.get("folds", [])):\n'
        '        n_train = len(fold.get("train", []))\n'
        '        n_val = len(fold.get("val", []))\n'
        '        print(f"  Fold {fold_idx + 1}: train={n_train}, val={n_val}")\n'
        'except Exception as e:\n'
        '    print(f"K-Fold split error: {e}")\n'
    ))

    # Cell: Create data.yaml
    cells.append(nbformat.v4.new_code_cell(
        '# Create data.yaml -- the configuration file YOLOv4 uses to find\n'
        '# training/validation images, class count (nc=1), and class names.\n'
        'try:\n'
        '    from scripts.create_data_yaml import create_data_yaml\n'
        '\n'
        '    success = create_data_yaml(dataset_dir=output_dir)\n'
        '\n'
        '    if success:\n'
        '        yaml_path = os.path.join(output_dir, "data.yaml")\n'
        '        print("data.yaml created successfully!")\n'
        '        with open(yaml_path, "r") as f:\n'
        '            print(f"\\nContents of data.yaml:\\n{f.read()}")\n'
        '    else:\n'
        '        print("Failed to create data.yaml")\n'
        'except Exception as e:\n'
        '    print(f"data.yaml creation error: {e}")\n'
    ))

    return cells


def _create_phase2_cells():
    """Build Phase 2: Model Architecture code cells."""
    cells = []

    # Section header with YOLOv4 architecture explanation
    cells.append(nbformat.v4.new_markdown_cell(
        "## 3. Model Architecture\n"
        "\n"
        "### YOLOv4 Three-Tier Architecture\n"
        "\n"
        "YOLOv4 is a single-stage object detector with three main components:\n"
        "\n"
        "- **CSPDarknet53 Backbone** (feature extraction): Uses Cross Stage Partial "
        "connections that split feature maps into two paths -- one goes through dense "
        "layers, the other is a shortcut. This improves gradient flow during training "
        "and reduces computational cost compared to standard ResNet backbones.\n"
        "\n"
        "- **PANet Neck** (feature fusion): The Path Aggregation Network fuses features "
        "at multiple spatial scales (13x13, 26x26, 52x52). Low-resolution feature maps "
        "capture large objects; high-resolution maps capture small objects. PANet connects "
        "them bidirectionally so each scale benefits from information at all others.\n"
        "\n"
        "- **YOLO Detection Head** (prediction): At each of the 3 scales, the head "
        "predicts bounding boxes (x, y, w, h), objectness confidence, and class "
        "probabilities. Each scale uses 3 anchor boxes as templates, for 9 total.\n"
        "\n"
        "### Transfer Learning\n"
        "\n"
        "We start from **COCO pre-trained weights** (trained on 80 object classes, "
        "330K images). The backbone already knows general visual features (edges, "
        "textures, shapes). We fine-tune it for face detection, adapting these "
        "features to our specific task.\n"
        "\n"
        "### Why nc=1?\n"
        "\n"
        "Setting `nc=1` (number of classes = 1) simplifies the detection head's "
        "classification branch to a single \"face\" class. This means the model only "
        "needs to learn *where* faces are (localization), not *what category* they "
        "belong to, which makes training faster and more reliable on a small dataset.\n"
    ))

    # Cell: Download COCO weights
    cells.append(nbformat.v4.new_code_cell(
        '# Download COCO pre-trained weights for transfer learning.\n'
        '# These weights provide general object detection features that we fine-tune.\n'
        'try:\n'
        '    from scripts.download_weights import download_coco_weights\n'
        '\n'
        '    weights_dir = os.path.join(CHECKPOINT_DIR, "pretrained")\n'
        '    os.makedirs(weights_dir, exist_ok=True)\n'
        '\n'
        '    weights_path = download_coco_weights(\n'
        '        output_dir=weights_dir,\n'
        '        force=False\n'
        '    )\n'
        '    print(f"COCO weights downloaded to: {weights_path}")\n'
        'except Exception as e:\n'
        '    print(f"Weight download error: {e}")\n'
        '    weights_path = None\n'
    ))

    # Cell: Load model and configure for single class
    cells.append(nbformat.v4.new_code_cell(
        '# Load YOLOv4 with COCO weights and reconfigure for single-class (face) detection.\n'
        '# The classification head is replaced to output 1 class instead of 80.\n'
        'try:\n'
        '    from scripts.load_model import load_yolov4_model\n'
        '    from scripts.configure_model import configure_single_class\n'
        '\n'
        '    model = load_yolov4_model(\n'
        '        nc=1,\n'
        '        pretrained=weights_path is not None,\n'
        '        weights_path=weights_path,\n'
        '        inference=False\n'
        '    )\n'
        '\n'
        '    # Apply custom anchors if available\n'
        '    custom_anchors = None\n'
        '    if os.path.exists(anchors_path):\n'
        '        with open(anchors_path, "r") as f:\n'
        '            anchor_data = f.read().strip()\n'
        '        print(f"Custom anchors loaded: {anchor_data}")\n'
        '\n'
        '    model = configure_single_class(model, anchors=custom_anchors, nc=1)\n'
        '\n'
        '    # Print model summary\n'
        '    total_params = sum(p.numel() for p in model.parameters())\n'
        '    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)\n'
        '    print(f"\\nModel configured for single-class face detection (nc=1)")\n'
        '    print(f"  Total parameters: {total_params:,}")\n'
        '    print(f"  Trainable parameters: {trainable_params:,}")\n'
        'except Exception as e:\n'
        '    print(f"Model setup error: {e}")\n'
    ))

    return cells


def _create_phase3_cells():
    """Build Phase 3: Training Pipeline code cells."""
    cells = []

    # Section header with training rationale
    cells.append(nbformat.v4.new_markdown_cell(
        "## 4. Training\n"
        "\n"
        "### Hyperparameter Choices\n"
        "\n"
        "Training hyperparameters are carefully chosen for **transfer learning on a small dataset**:\n"
        "\n"
        "| Parameter | Value | Rationale |\n"
        "|-----------|-------|-----------|\n"
        "| Learning rate | 0.0001 | Lower than typical (0.001) to prevent **catastrophic forgetting** -- too high a LR would destroy the useful COCO features in the backbone |\n"
        "| Batch size | 8 | Fits Colab T4 GPU memory (16GB). Smaller batches also provide more gradient updates per epoch, which helps on small datasets |\n"
        "| Optimizer | Adam | Better convergence than SGD for transfer learning -- adaptive learning rates help when different layers need different update magnitudes |\n"
        "| Epochs | 100 | Upper bound; early stopping will halt training when validation mAP plateaus |\n"
        "\n"
        "### CIoU Loss\n"
        "\n"
        "YOLOv4 uses **Complete IoU (CIoU) loss** for bounding box regression, which considers:\n"
        "1. **Overlap area** (standard IoU)\n"
        "2. **Center point distance** between predicted and ground truth boxes\n"
        "3. **Aspect ratio consistency** between predicted and ground truth boxes\n"
        "\n"
        "This provides richer gradient signal than standard IoU loss, leading to faster "
        "convergence and better bounding box localization.\n"
        "\n"
        "### Data Augmentation\n"
        "\n"
        "- **Horizontal flip (p=0.5):** Faces are roughly symmetric, so flipping doubles effective dataset size\n"
        "- **Small rotation (-10 to +10 degrees):** Accounts for natural head tilt\n"
        "- **Color jitter:** Improves robustness to lighting variations (complementing Yale's lighting conditions)\n"
        "- **No mosaic/mixup:** Disabled because Yale images have single faces; mosaic would create unrealistic multi-face composites\n"
        "\n"
        "### Checkpointing & Early Stopping\n"
        "\n"
        "- **Checkpointing:** Model weights saved to Google Drive every 10 epochs. If Colab disconnects, training resumes from the last checkpoint.\n"
        "- **Early stopping:** Monitors validation mAP; stops after 10-15 epochs without improvement to prevent overfitting.\n"
    ))

    # Cell: Configure training
    cells.append(nbformat.v4.new_code_cell(
        '# Configure training hyperparameters for transfer learning.\n'
        '# Use 0.0001 (not default 0.001) to preserve COCO features during fine-tuning.\n'
        'try:\n'
        '    from scripts.configure_training import TrainingConfig\n'
        '\n'
        '    config = TrainingConfig(\n'
        '        batch_size=8,\n'
        '        learning_rate=0.0001,\n'
        '        epochs=100,\n'
        '        img_size=416,\n'
        '        optimizer="adam",\n'
        '        checkpoint_dir=CHECKPOINT_DIR,\n'
        '        anchors_path=anchors_path if os.path.exists(anchors_path) else "",\n'
        '        data_yaml=os.path.join(output_dir, "data.yaml"),\n'
        '        kfold_splits=os.path.join(output_dir, "k_fold_splits.json"),\n'
        '        pretrained_weights=weights_path or "",\n'
        '    )\n'
        '\n'
        '    print("Training configuration:")\n'
        '    print(f"  Batch size: {config.batch_size}")\n'
        '    print(f"  Learning rate: {config.learning_rate}")\n'
        '    print(f"  Epochs: {config.epochs}")\n'
        '    print(f"  Image size: {config.img_size}")\n'
        '    print(f"  Optimizer: {config.optimizer}")\n'
        '    print(f"  Checkpoint dir: {config.checkpoint_dir}")\n'
        'except Exception as e:\n'
        '    print(f"Training config error: {e}")\n'
    ))

    # Cell: Run training
    cells.append(nbformat.v4.new_code_cell(
        '# Run the training loop with checkpoint resumption and early stopping.\n'
        '# If a previous checkpoint exists on Drive, training resumes from there.\n'
        'try:\n'
        '    from scripts.train_model import (\n'
        '        train_model, create_dataloaders,\n'
        '        CheckpointManager, EarlyStopping\n'
        '    )\n'
        '\n'
        '    # Check for existing checkpoint to resume from\n'
        '    existing_checkpoints = [\n'
        '        f for f in os.listdir(CHECKPOINT_DIR)\n'
        '        if f.endswith(".pth") and f.startswith("checkpoint")\n'
        '    ] if os.path.exists(CHECKPOINT_DIR) else []\n'
        '\n'
        '    if existing_checkpoints:\n'
        '        latest = sorted(existing_checkpoints)[-1]\n'
        '        resume_path = os.path.join(CHECKPOINT_DIR, latest)\n'
        '        print(f"Resuming from checkpoint: {resume_path}")\n'
        '    else:\n'
        '        resume_path = None\n'
        '        print("Starting training from scratch")\n'
        '\n'
        '    # Create dataloaders for current fold\n'
        '    current_fold = 0\n'
        '    train_loader, val_loader = create_dataloaders(\n'
        '        config=config,\n'
        '        fold=current_fold\n'
        '    )\n'
        '    print(f"Dataloaders created for fold {current_fold + 1}")\n'
        '    print(f"  Training batches: {len(train_loader)}")\n'
        '    print(f"  Validation batches: {len(val_loader)}")\n'
        '\n'
        '    # Initialize checkpoint manager and early stopping\n'
        '    ckpt_manager = CheckpointManager(\n'
        '        checkpoint_dir=CHECKPOINT_DIR,\n'
        '        save_interval=10\n'
        '    )\n'
        '    early_stopper = EarlyStopping(patience=15)\n'
        '\n'
        '    # Run training\n'
        '    device = "cuda" if torch.cuda.is_available() else "cpu"\n'
        '    history = train_model(\n'
        '        model=model,\n'
        '        train_loader=train_loader,\n'
        '        val_loader=val_loader,\n'
        '        config=config,\n'
        '        device=device,\n'
        '        checkpoint_manager=ckpt_manager,\n'
        '        early_stopping=early_stopper,\n'
        '        resume_path=resume_path\n'
        '    )\n'
        '    print(f"\\nTraining complete! Final epoch: {len(history.get(\'train_loss\', []))}")\n'
        'except Exception as e:\n'
        '    print(f"Training error: {e}")\n'
    ))

    return cells


def _create_phase4_cells():
    """Build Phase 4: Evaluation code cells."""
    cells = []

    # Section header with metric explanations
    cells.append(nbformat.v4.new_markdown_cell(
        "## 5. Evaluation\n"
        "\n"
        "### Detection Metrics Explained\n"
        "\n"
        "Each metric captures a different aspect of detection quality:\n"
        "\n"
        "| Metric | Formula | Interpretation |\n"
        "|--------|---------|----------------|\n"
        "| **Precision** | TP / (TP + FP) | Of all detections, how many are correct? High precision = few false alarms |\n"
        "| **Recall** | TP / (TP + FN) | Of all actual faces, how many did we find? High recall = few missed faces |\n"
        "| **F1-Score** | 2 * P * R / (P + R) | Harmonic mean balancing precision and recall -- single number summarizing both |\n"
        "| **mAP@0.5** | Mean AP at IoU >= 0.5 | Standard COCO metric. A prediction is \"correct\" if it overlaps 50%+ with ground truth |\n"
        "| **AUC** | Area under ROC curve | Overall discriminative ability across all confidence thresholds (0 to 1) |\n"
        "\n"
        "**Key terms:**\n"
        "- **TP (True Positive):** Detection correctly overlaps a ground truth face (IoU >= 0.5)\n"
        "- **FP (False Positive):** Detection with no matching ground truth (false alarm)\n"
        "- **FN (False Negative):** Ground truth face with no matching detection (missed face)\n"
        "- **IoU (Intersection over Union):** Overlap between predicted and ground truth boxes, ranging from 0 (no overlap) to 1 (perfect match). Threshold of 0.5 means the prediction must cover at least half the ground truth area.\n"
        "\n"
        "### K-Fold Aggregation\n"
        "\n"
        "We report **mean +/- standard deviation** across all K folds. This gives both "
        "the expected performance (mean) and the confidence interval (std). A large std "
        "indicates the model is sensitive to which data is used for validation.\n"
    ))

    # Cell: Core metrics (P, R, F1, mAP)
    cells.append(nbformat.v4.new_code_cell(
        '# Compute core detection metrics on validation predictions.\n'
        '# These use IoU-based matching to classify each detection as TP or FP.\n'
        'try:\n'
        '    from scripts.compute_metrics import (\n'
        '        compute_precision_recall_f1,\n'
        '        compute_map_at_50\n'
        '    )\n'
        '\n'
        '    # Evaluate on validation predictions\n'
        '    metrics = compute_precision_recall_f1(\n'
        '        predictions=val_predictions,\n'
        '        ground_truths=val_ground_truths\n'
        '    )\n'
        '\n'
        '    map_score = compute_map_at_50(\n'
        '        predictions=val_predictions,\n'
        '        ground_truths=val_ground_truths\n'
        '    )\n'
        '\n'
        '    print("Detection Metrics:")\n'
        '    print(f"  Precision: {metrics[\'precision\']:.4f}")\n'
        '    print(f"  Recall:    {metrics[\'recall\']:.4f}")\n'
        '    print(f"  F1-Score:  {metrics[\'f1\']:.4f}")\n'
        '    print(f"  mAP@0.5:  {map_score:.4f}")\n'
        'except Exception as e:\n'
        '    print(f"Metrics computation error: {e}")\n'
    ))

    # Cell: AUC and confusion matrix
    cells.append(nbformat.v4.new_code_cell(
        '# AUC-ROC: measures the model\'s ability to distinguish faces from background\n'
        '# across all confidence thresholds. Higher AUC = better discrimination.\n'
        '# Confusion matrix: counts of TP, FP, FN, TN for a fixed threshold.\n'
        'try:\n'
        '    from scripts.compute_metrics import (\n'
        '        compute_auc_roc,\n'
        '        compute_confusion_matrix\n'
        '    )\n'
        '\n'
        '    auc_result = compute_auc_roc(\n'
        '        predictions=val_predictions,\n'
        '        ground_truths=val_ground_truths\n'
        '    )\n'
        '\n'
        '    cm = compute_confusion_matrix(\n'
        '        predictions=val_predictions,\n'
        '        ground_truths=val_ground_truths\n'
        '    )\n'
        '\n'
        '    print(f"AUC-ROC: {auc_result[\'auc\']:.4f}")\n'
        '    print(f"\\nConfusion Matrix:")\n'
        '    print(f"  TP: {cm[\'tp\']}, FP: {cm[\'fp\']}")\n'
        '    print(f"  FN: {cm[\'fn\']}, TN: {cm[\'tn\']}")\n'
        'except Exception as e:\n'
        '    print(f"AUC/Confusion matrix error: {e}")\n'
    ))

    # Cell: K-Fold aggregation
    cells.append(nbformat.v4.new_code_cell(
        '# Aggregate metrics across all K folds.\n'
        '# Mean gives expected performance; std gives confidence in the estimate.\n'
        'try:\n'
        '    from scripts.evaluate_kfold import evaluate_kfold\n'
        '    from scripts.aggregate_metrics import aggregate_kfold_metrics\n'
        '\n'
        '    kfold_results = evaluate_kfold(\n'
        '        model=model,\n'
        '        config=config,\n'
        '        device=device\n'
        '    )\n'
        '\n'
        '    aggregated = aggregate_kfold_metrics(kfold_results)\n'
        '\n'
        '    print("K-Fold Aggregated Results (mean +/- std):")\n'
        '    print(f"  Precision: {aggregated[\'precision_mean\']:.4f} +/- {aggregated[\'precision_std\']:.4f}")\n'
        '    print(f"  Recall:    {aggregated[\'recall_mean\']:.4f} +/- {aggregated[\'recall_std\']:.4f}")\n'
        '    print(f"  F1-Score:  {aggregated[\'f1_mean\']:.4f} +/- {aggregated[\'f1_std\']:.4f}")\n'
        '    print(f"  mAP@0.5:  {aggregated[\'map_mean\']:.4f} +/- {aggregated[\'map_std\']:.4f}")\n'
        '    print(f"  AUC:       {aggregated[\'auc_mean\']:.4f} +/- {aggregated[\'auc_std\']:.4f}")\n'
        'except Exception as e:\n'
        '    print(f"K-Fold aggregation error: {e}")\n'
    ))

    return cells


def _create_phase5_cells():
    """Build Phase 5: Inference & Visualization code cells."""
    cells = []

    # Section header with visualization interpretation guide
    cells.append(nbformat.v4.new_markdown_cell(
        "## 6. Inference & Visualization\n"
        "\n"
        "### How to Interpret the Visualizations\n"
        "\n"
        "This section generates several plots. Here is what to look for in each:\n"
        "\n"
        "- **Loss curves (training vs. validation):** Both should decrease over epochs. "
        "If validation loss starts increasing while training loss continues to decrease, "
        "the model is **overfitting** -- memorizing training data rather than learning "
        "general face features. Early stopping catches this automatically.\n"
        "\n"
        "- **Precision-Recall (PR) curve:** Shows the trade-off between precision and "
        "recall at different confidence thresholds. The area under this curve is AP "
        "(Average Precision). A curve closer to the top-right corner indicates better "
        "performance. Lowering the confidence threshold increases recall but may decrease "
        "precision (more false alarms).\n"
        "\n"
        "- **ROC curve:** Plots True Positive Rate vs. False Positive Rate. A curve closer "
        "to the **top-left corner** indicates better discrimination. The diagonal line "
        "represents random guessing (AUC = 0.5). Our target is AUC > 0.8.\n"
        "\n"
        "- **Detection grid:** Visual overlay of predicted bounding boxes on sample images. "
        "Green boxes indicate confident detections. Check for missed faces (FN) and "
        "spurious detections (FP).\n"
    ))

    # Cell: Run inference
    cells.append(nbformat.v4.new_code_cell(
        '# Run inference on validation images using the best checkpoint.\n'
        '# NMS (Non-Maximum Suppression) removes duplicate detections for the same face.\n'
        'try:\n'
        '    from scripts.run_inference import load_model_for_inference, run_inference\n'
        '\n'
        '    # Load best model from checkpoint directory\n'
        '    best_weights = os.path.join(CHECKPOINT_DIR, "best_model.pth")\n'
        '    if os.path.exists(best_weights):\n'
        '        inference_model = load_model_for_inference(\n'
        '            checkpoint_path=best_weights,\n'
        '            num_classes=1,\n'
        '            device=device\n'
        '        )\n'
        '\n'
        '        # Run inference on test images\n'
        '        test_dir = os.path.join(output_dir, "images", "val")\n'
        '        test_images = [\n'
        '            os.path.join(test_dir, f) for f in os.listdir(test_dir)\n'
        '            if f.endswith((".png", ".jpg", ".jpeg"))\n'
        '        ][:10]  # Limit to 10 sample images\n'
        '\n'
        '        all_detections = []\n'
        '        for img_path in test_images:\n'
        '            detections = run_inference(\n'
        '                model=inference_model,\n'
        '                image_path=img_path,\n'
        '                conf_thresh=0.25,\n'
        '                nms_thresh=0.45\n'
        '            )\n'
        '            all_detections.append(detections)\n'
        '            print(f"  {os.path.basename(img_path)}: {len(detections)} detections")\n'
        '\n'
        '        total = sum(len(d) for d in all_detections)\n'
        '        print(f"\\nTotal detections: {total} across {len(test_images)} images")\n'
        '    else:\n'
        '        print(f"Best model not found at {best_weights}")\n'
        '        print("Complete training first.")\n'
        'except Exception as e:\n'
        '    print(f"Inference error: {e}")\n'
    ))

    # Cell: Plot loss curves
    cells.append(nbformat.v4.new_code_cell(
        '# Plot training vs. validation loss curves.\n'
        '# Watch for divergence: val loss increasing = overfitting signal.\n'
        'try:\n'
        '    from scripts.visualize_training import plot_loss_curves\n'
        '    import matplotlib.pyplot as plt\n'
        '\n'
        '    if "history" in dir() and history is not None:\n'
        '        plot_loss_curves(history)\n'
        '        plt.show()\n'
        '        print("Loss curves plotted successfully")\n'
        '    else:\n'
        '        print("No training history available. Run training first.")\n'
        'except Exception as e:\n'
        '    print(f"Loss curve plotting error: {e}")\n'
    ))

    # Cell: Plot PR and ROC curves
    cells.append(nbformat.v4.new_code_cell(
        '# Plot PR curve (precision vs recall trade-off) and ROC curve.\n'
        '# PR curve area = AP. ROC curve area = AUC.\n'
        'try:\n'
        '    from scripts.visualize_metrics import plot_pr_curve, plot_roc_curve\n'
        '    import matplotlib.pyplot as plt\n'
        '\n'
        '    # Plot Precision-Recall curve\n'
        '    plot_pr_curve(\n'
        '        predictions=val_predictions,\n'
        '        ground_truths=val_ground_truths\n'
        '    )\n'
        '    plt.show()\n'
        '\n'
        '    # Plot ROC curve\n'
        '    plot_roc_curve(\n'
        '        predictions=val_predictions,\n'
        '        ground_truths=val_ground_truths\n'
        '    )\n'
        '    plt.show()\n'
        '\n'
        '    print("PR and ROC curves plotted successfully")\n'
        'except Exception as e:\n'
        '    print(f"Metrics visualization error: {e}")\n'
    ))

    # Cell: Draw detections and save grid
    cells.append(nbformat.v4.new_code_cell(
        '# Draw bounding boxes on sample images and create a comparison grid.\n'
        '# Green boxes = confident detections. Check for missed/spurious faces.\n'
        'try:\n'
        '    from scripts.visualize_detections import draw_detections, save_detection_grid\n'
        '    import matplotlib.pyplot as plt\n'
        '\n'
        '    # Draw detections on sample images\n'
        '    annotated_images = []\n'
        '    for img_path, detections in zip(test_images[:6], all_detections[:6]):\n'
        '        annotated = draw_detections(img_path, detections)\n'
        '        annotated_images.append(annotated)\n'
        '\n'
        '    # Save detection grid to results directory\n'
        '    grid_path = os.path.join(RESULTS_DIR, "detection_grid.png")\n'
        '    save_detection_grid(\n'
        '        images=annotated_images,\n'
        '        output_path=grid_path\n'
        '    )\n'
        '\n'
        '    # Display inline\n'
        '    from PIL import Image\n'
        '    grid_img = Image.open(grid_path)\n'
        '    plt.figure(figsize=(16, 10))\n'
        '    plt.imshow(grid_img)\n'
        '    plt.axis("off")\n'
        '    plt.title("Detection Results Grid")\n'
        '    plt.show()\n'
        '\n'
        '    print(f"Detection grid saved to: {grid_path}")\n'
        'except Exception as e:\n'
        '    print(f"Detection visualization error: {e}")\n'
    ))

    return cells


def _create_summary_cells():
    """Build Summary section cells."""
    cells = []

    # Markdown: Results Summary
    cells.append(nbformat.v4.new_markdown_cell(
        "## Results Summary\n"
        "\n"
        "The following table summarizes the K-Fold aggregated detection "
        "metrics from training YOLOv4 on the Yale Face Dataset.\n"
        "\n"
        "| Metric | Mean | Std |\n"
        "|--------|------|-----|\n"
        "| Precision | - | - |\n"
        "| Recall | - | - |\n"
        "| F1-Score | - | - |\n"
        "| mAP@0.5 | - | - |\n"
        "| AUC | - | - |\n"
        "\n"
        "*Values will be populated after training and evaluation.*"
    ))

    # Code: Print final summary and save results
    cells.append(nbformat.v4.new_code_cell(
        '# Print final summary and save results to JSON\n'
        'import json\n'
        '\n'
        'try:\n'
        '    results = {\n'
        '        "model": "YOLOv4",\n'
        '        "dataset": "Yale Face Dataset",\n'
        '        "num_classes": 1,\n'
        '        "class_names": ["face"],\n'
        '    }\n'
        '\n'
        '    # Add aggregated metrics if available\n'
        '    if "aggregated" in dir() and aggregated is not None:\n'
        '        results["metrics"] = aggregated\n'
        '        print("Final Results:")\n'
        '        print(f"  Precision: {aggregated.get(\'precision_mean\', \'N/A\')}")\n'
        '        print(f"  Recall:    {aggregated.get(\'recall_mean\', \'N/A\')}")\n'
        '        print(f"  F1-Score:  {aggregated.get(\'f1_mean\', \'N/A\')}")\n'
        '        print(f"  mAP@0.5:  {aggregated.get(\'map_mean\', \'N/A\')}")\n'
        '        print(f"  AUC:       {aggregated.get(\'auc_mean\', \'N/A\')}")\n'
        '    else:\n'
        '        print("No aggregated metrics available yet.")\n'
        '        print("Complete training and evaluation to see results.")\n'
        '\n'
        '    # Save results JSON\n'
        '    results_path = os.path.join(RESULTS_DIR, "final_results.json")\n'
        '    with open(results_path, "w") as f:\n'
        '        json.dump(results, f, indent=2, default=str)\n'
        '    print(f"\\nResults saved to: {results_path}")\n'
        'except Exception as e:\n'
        '    print(f"Results summary error: {e}")\n'
    ))

    # Markdown: Next Steps
    cells.append(nbformat.v4.new_markdown_cell(
        "## Next Steps\n"
        "\n"
        "After completing the initial training and evaluation:\n"
        "\n"
        "1. **Hyperparameter Tuning**: Adjust learning rate, batch size, "
        "and augmentation parameters based on validation metrics\n"
        "2. **Additional Data**: Consider augmenting the Yale dataset "
        "with additional face images for improved generalization\n"
        "3. **Model Export**: Export the trained model to ONNX format "
        "for deployment in production environments\n"
        "4. **Cross-Dataset Evaluation**: Test on WIDER FACE or FDDB "
        "to assess generalization capability\n"
        "5. **Architecture Variants**: Compare with YOLOv4-tiny for "
        "faster inference on edge devices\n"
    ))

    return cells


def _build_cells():
    """Build the ordered list of notebook cells.

    Returns a list of nbformat cell objects representing the complete
    notebook structure: setup, phases 1-5, and summary.
    """
    cells = []
    cells.extend(_create_setup_cells())
    cells.extend(_create_phase1_cells())
    cells.extend(_create_phase2_cells())
    cells.extend(_create_phase3_cells())
    cells.extend(_create_phase4_cells())
    cells.extend(_create_phase5_cells())
    cells.extend(_create_summary_cells())
    return cells


def generate_notebook():
    """Generate the YOLOv4 Face Detection Colab notebook.

    Creates a structured notebook with environment verification,
    Drive mounting, dependency installation, and phase code cells.
    Validates and writes to notebooks/YOLOv4_Face_Detection_Yale.ipynb.

    Returns:
        nbformat.NotebookNode: The generated notebook object.
    """
    nb = nbformat.v4.new_notebook()
    nb.metadata = _create_metadata()
    nb.cells = _build_cells()

    # Validate before writing
    nbformat.validate(nb)

    # Ensure output directory exists
    os.makedirs(NOTEBOOK_DIR, exist_ok=True)

    nbformat.write(nb, NOTEBOOK_PATH)
    return nb


def main():
    """Entry point: generate notebook and print summary."""
    nb = generate_notebook()
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    markdown_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    print(
        f"Generated notebook with {len(nb.cells)} cells "
        f"({len(code_cells)} code, {len(markdown_cells)} markdown)"
    )
    print(f"Written to: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
