---
phase: 01-dataset-preparation
plan: 03
subsystem: dataset-preparation
tags: [yolo, scikit-learn, kfold-cross-validation, subject-level-stratification, data-yaml]

# Dependency graph
requires:
  - phase: 01-dataset-preparation
    plan: 02
    provides: YOLO format dataset with normalized annotations
provides:
  - K-Fold cross-validation splits with subject-level GroupKFold (prevents data leakage)
  - data.yaml configuration file for YOLO training (paths, classes, class names)
  - Validation dataset creation for specific K-Fold folds
affects: [02-model-architecture, 03-training-pipeline, 04-evaluation-metrics]

# Tech tracking
tech-stack:
  added: [scikit-learn, pyyaml]
  patterns: [subject-level K-Fold cross-validation, GroupKFold for data leakage prevention, YAML configuration management]

key-files:
  created: [scripts/create_kfold_splits.py, scripts/create_data_yaml.py]
  modified: []

key-decisions:
  - "K=5 folds for cross-validation (configurable to K=10) - balances evaluation robustness with computational efficiency for small dataset"
  - "Subject-level GroupKFold from scikit-learn - ensures all images from same subject stay in same fold to prevent data leakage"
  - "data.yaml validation checks for nc=1 and names=['face'] - enforces single-class face detection requirements"
  - "K-Fold splits saved to JSON for reproducibility and reusability across training runs"

patterns-established:
  - "Pattern: Subject-level cross-validation - use GroupKFold with subject IDs as groups to prevent data leakage"
  - "Pattern: K-Fold split persistence - save splits to JSON for reproducibility and easy validation"
  - "Pattern: data.yaml configuration - use pyyaml for clean, readable YAML output with default_flow_style=False"
  - "Pattern: CLI validation - include --validate flag to check configuration integrity without making changes"

requirements-completed: [DAT-03, DAT-04]

# Metrics
duration: 3min
completed: 2026-03-16T16:50:51Z
---

# Phase 1: Plan 3 Summary

**K-Fold cross-validation with subject-level GroupKFold splitting preventing data leakage and YOLO data.yaml configuration for single-class face detection**

## Performance

- **Duration:** 3 min
- **Started:** 2026-03-16T16:48:17Z
- **Completed:** 2026-03-16T16:50:51Z
- **Tasks:** 2/2 complete
- **Files modified:** 2

## Accomplishments

- **K-Fold cross-validation implementation** - Created subject-level GroupKFold splitting using scikit-learn to prevent data leakage across folds, with configurable K=5 or K=10 splits and validation for no subject overlap
- **data.yaml configuration** - Generated YOLO training configuration with correct paths, single-class detection (nc=1, names=['face']), and K-Fold integration for validation set management
- **Validation ready** - Both scripts integrate with existing validation framework, tested on sample fixtures, all validation checks pass

## Task Commits

Each task was committed atomically:

1. **Task 1: Implement K-Fold cross-validation splitting** - `328d8d2` (feat)
2. **Task 2: Create data.yaml configuration file** - `d36a7d3` (feat)

**Plan metadata:** [to be created in final commit] (docs: complete plan)

## Files Created/Modified

- `scripts/create_kfold_splits.py` - K-Fold cross-validation splitting with subject-level stratification
  - Uses sklearn GroupKFold for subject-level splitting
  - Extracts subject IDs from Yale dataset filenames (subject01.centerlight.png)
  - Validates no data leakage: no subject appears in both train and val for any fold
  - Saves splits to k_fold_splits.json for reproducibility
  - Supports creating validation directories for specific folds (--split_fold N)
  - Includes comprehensive validation and error handling
  - Default K=5 folds (configurable to K=10)
  - Random state=42 for reproducibility

- `scripts/create_data_yaml.py` - YOLO data.yaml configuration file generator
  - Creates data.yaml with dataset paths (path, train, val)
  - Configures single-class face detection (nc=1, names=['face'])
  - Validates paths exist and directories contain images
  - Supports K-Fold integration with --fold flag
  - Validates configuration integrity with --validate flag
  - Uses pyyaml for clean, readable YAML output
  - Checks train/val directory structure

## Decisions Made

- **K=5 folds for cross-validation** - Default of 5 folds balances evaluation robustness with computational efficiency for small dataset (165 images). Configurable to K=10 for more robust evaluation if needed.

- **Subject-level GroupKFold from scikit-learn** - Ensures all images from the same subject stay in the same fold, preventing data leakage. Critical for Yale dataset where each subject has 11 images in different lighting conditions.

- **data.yaml validation for single-class detection** - Enforces nc=1 and names=['face'] to match YOLOv4 configuration requirements for single-class face detection. Prevents configuration errors during training.

- **K-Fold splits saved to JSON** - Saves split indices and subject lists to k_fold_splits.json for reproducibility and easy validation across training runs. Enables consistent evaluation and result comparison.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

- **Encoding issue with approximately symbol (≈)** - Fixed by replacing with tilde (~) character for Windows console compatibility. Changed `≈` to `~` in summary output.

- **Test fixture modification during testing** - Test fixtures were modified during script testing. Reset fixtures after testing to maintain clean git state.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- **K-Fold cross-validation ready** - Script tested on sample fixtures, validation passes. User can create K-Fold splits by running `python scripts/create_kfold_splits.py --dataset_dir yale_face_dataset` and create validation directories for specific folds with `--split_fold N`.

- **data.yaml configuration ready** - Script tested, generates correct YOLO configuration. User can run `python scripts/create_data_yaml.py --dataset_dir yale_face_dataset` after K-Fold splitting.

- **Complete Phase 1 workflow** - Phase 1 now has all required components: YOLO format conversion (plan 01-02), custom anchor generation (plan 01-02), K-Fold cross-validation (plan 01-03), and data.yaml configuration (plan 01-03).

- **Ready for Phase 2** - YOLOv4 model architecture setup can now use the prepared dataset with K-Fold splits and data.yaml configuration.

- **No blockers** - Both scripts integrate with existing validation framework. Sample fixtures confirm correct behavior.

---
*Phase: 01-dataset-preparation*
*Plan: 03*
*Completed: 2026-03-16*
