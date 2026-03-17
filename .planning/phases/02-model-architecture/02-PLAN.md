---
phase: 02-model-architecture
plan: 01
type: execute
wave: 0
depends_on: [01-dataset-preparation]
files_modified:
  - scripts/load_model.py
  - scripts/configure_model.py
  - scripts/download_weights.py
  - scripts/validate_model.py
  - scripts/test_model_loading.py
  - output/model_weights/
autonomous: true
requirements: [MOD-01, MOD-02, MOD-03]
user_setup: []
must_haves:
  truths:
    - "Tianxiaomo/pytorch-YOLOv4 framework is cloned and installed"
    - "YOLOv4 model loads successfully with CSPDarknet53 backbone, PANet neck, and YOLO detection head"
    - "Model is configured for single-class face detection (nc=1) with custom anchor boxes from Phase 1"
    - "COCO pre-trained weights load successfully and transfer to face detection task"
    - "Fine-tuning layers are properly configured for the new domain"
  artifacts:
    - path: "scripts/load_model.py"
      provides: "Model loading script with architecture verification"
      exports: ["load_yolov4_model", "print_model_summary", "verify_backbone_neck_head"]
    - path: "scripts/configure_model.py"
      provides: "Model configuration for face detection with custom anchors"
      exports: ["configure_single_class", "load_custom_anchors", "setup_fine_tuning"]
    - path: "scripts/download_weights.py"
      provides: "COCO pre-trained weights download and verification"
      exports: ["download_coco_weights", "verify_weights_compatibility"]
    - path: "scripts/validate_model.py"
      provides: "Model validation script to verify all MOD requirements"
      exports: ["--verify-architecture", "--verify-anchors", "--verify-weights", "--verify-finetuning"]
    - path: "scripts/test_model_loading.py"
      provides: "Unit tests for model loading and configuration"
      exports: ["test_model_load", "test_anchor_loading", "test_weight_loading"]
    - path: "output/model_weights/yolov4_coco_pretrained.pth"
      provides: "COCO pre-trained weights for transfer learning"
  key_links:
    - from: "scripts/configure_model.py"
      to: "yale_face_dataset/anchors.txt"
      via: "Loads custom anchor boxes generated in Phase 1"
      pattern: "read.*anchors\\.txt"
    - from: "scripts/download_weights.py"
      to: "https://github.com/Tianxiaomo/pytorch-YOLOv4"
      via: "Downloads official COCO pre-trained weights from repository"
      pattern: "requests\\.get.*weights"
    - from: "scripts/load_model.py"
      to: "pytorch-YOLOv4/"
      via: "Imports and instantiates YOLOv4 model from framework"
      pattern: "from.*YOLOv4.*import"
---

<objective>
Load and configure YOLOv4 model architecture with CSPDarknet53 backbone, PANet neck, and YOLO detection head for single-class face detection, integrating custom anchor boxes from Phase 1 and COCO pre-trained weights for transfer learning.

Purpose: Phase 2 establishes the model architecture foundation by implementing MOD-01 (framework loading), MOD-02 (configuration for face detection), and MOD-03 (transfer learning setup). This enables the training pipeline in Phase 3 and ensures the model is properly configured before training begins.

Output: Fully configured YOLOv4 model ready for training with custom anchors, COCO pre-trained weights loaded, and fine-tuning layers configured for face detection.
</objective>

<execution_context>
@C:/Users/sachi/.claude/get-shit-done/workflows/execute-plan.md
@C:/Users/sachi/.claude/get-shit-done/templates/summary.md
</execution_context>

<context>
@.planning/PROJECT.md
@.planning/ROADMAP.md
@.planning/STATE.md
@.planning/REQUIREMENTS.md
@.planning/research/STACK.md
@.planning/phases/01-dataset-preparation/01-VALIDATION.md
</context>

<tasks>

<task type="auto">
  <name>Task 1: Clone and install Tianxiaomo/pytorch-YOLOv4 framework</name>
  <files>pytorch-YOLOv4/</files>
  <action>Clone the Tianxiaomo/pytorch-YOLOv4 repository and set up the framework:

1. **Clone repository**:
   ```bash
   git clone https://github.com/Tianxiaomo/pytorch-YOLOv4.git
   cd pytorch-YOLOv4
   ```

2. **Install dependencies**:
   - Check requirements.txt in the repository
   - Install any missing dependencies using pip
   - Verify PyTorch version compatibility (should work with PyTorch 1.8+)

3. **Verify repository structure**:
   - Ensure key files exist: YOLOv4.py, model.py, tool/utils.py
   - Verify model architecture files: CSPDarknet53.py, PANet.py, YOLOHead.py
   - Check for COCO weights download script or instructions

4. **Create local wrapper script** (scripts/load_model.py):
   - Import model classes from pytorch-YOLOv4 directory
   - Provide clean API for loading YOLOv4 model
   - Include error handling for missing dependencies
   - Add docstrings explaining model components

5. **Test framework installation**:
   - Import YOLOv4 module successfully
   - Instantiate a basic model without weights
   - Verify model structure (print summary)

Use subprocess for git operations and pip for dependency management. Handle network errors gracefully (retry logic for downloads).</action>
  <verify>
    <automated>python -c "from pytorch-YOLOv4.YOLOv4 import YOLOv4; print('Framework installed successfully')"</automated>
  </verify>
  <done>pytorch-YOLOv4 repository cloned, dependencies installed, and model imports successfully.</done>
</task>

<task type="auto">
  <name>Task 2: Create model loading script with architecture verification</name>
  <files>scripts/load_model.py</files>
  <action>Create comprehensive model loading script (scripts/load_model.py) that loads YOLOv4 and verifies architecture components:

1. **Core functions**:
   ```python
   def load_yolov4_model(nc=1, pretrained=False, weights_path=None):
       """Load YOLOv4 model with specified number of classes."""

   def print_model_summary(model, detailed=False):
       """Print model architecture summary with parameter counts."""

   def verify_backbone_neck_head(model):
       """Verify model has CSPDarknet53, PANet, and YOLO head components."""
   ```

2. **Architecture verification** (verify_backbone_neck_head):
   - Check model.modules() for CSPDarknet53 layers
   - Verify PANet structure exists in neck
   - Confirm YOLO detection head with 3 scale outputs (13x13, 26x26, 52x52)
   - Print component verification status (✓/✗ for each)
   - Return boolean: True if all components present

3. **Parameter counting** (print_model_summary):
   - Total parameters (~64M for full YOLOv4)
   - Trainable parameters
   - Backbone parameters (CSPDarknet53)
   - Neck parameters (PANet)
   - Head parameters (YOLO detection)
   - Format output: "Total: 64.2M | Backbone: 23.5M | Neck: 20.8M | Head: 19.9M"

4. **Model loading** (load_yolov4_model):
   - Load from pytorch-YOLOv4/YOLOv4.py
   - Set number of classes (nc=1 for face detection)
   - Optionally load pre-trained weights
   - Set model to evaluation mode by default
   - Return model object

5. **Command-line interface**:
   - `--nc`: Number of classes (default: 1)
   - `--weights`: Path to pre-trained weights (optional)
   - `--summary`: Print detailed model summary
   - `--verify`: Run architecture verification
   - `--output`: Save model to file

6. **Error handling**:
   - Handle missing framework files gracefully
   - Provide clear error messages for configuration issues
   - Validate model state after loading

Use argparse for CLI, torch for model operations, and sys for error codes (0=success, 1=error).</action>
  <verify>
    <automated>python scripts/load_model.py --nc 1 --summary --verify</automated>
  </verify>
  <done>load_model.py successfully loads YOLOv4, prints architecture summary, and verifies backbone/neck/head components.</done>
</task>

<task type="auto">
  <name>Task 3: Create model configuration script with custom anchor loading</name>
  <files>scripts/configure_model.py</files>
  <action>Create model configuration script (scripts/configure_model.py) that sets up single-class face detection with custom anchors:

1. **Core functions**:
   ```python
   def load_custom_anchors(anchors_path="yale_face_dataset/anchors.txt"):
       """Load custom anchor boxes from Phase 1 output."""

   def configure_single_class(model, anchors=None, nc=1):
       """Configure model for single-class face detection with custom anchors."""

   def setup_fine_tuning(model, freeze_backbone=False, freeze_neck=False):
       """Configure fine-tuning by freezing selected layers."""
   ```

2. **Anchor loading** (load_custom_anchors):
   - Read anchors.txt from Phase 1 output (18 comma-separated values)
   - Parse into 9 anchor boxes: [(w1,h1), (w2,h2), ..., (w9,h9)]
   - Validate format: exactly 18 values, all positive, sorted by area
   - Return as list of tuples and as flat array [w1,h1,w2,h2,...]
   - Handle file errors with clear messages

3. **Single-class configuration** (configure_single_class):
   - Update model's number of classes parameter to nc=1
   - Replace default COCO anchors with custom Yale anchors
   - Resize final detection head output for single class
   - Verify anchor dimensions match YOLOv4 expectations (9 anchors, 3 scales)
   - Print configuration summary: "Configured for 1 class with 9 custom anchors"

4. **Fine-tuning setup** (setup_fine_tuning):
   - Freeze backbone layers if freeze_backbone=True (CSPDarknet53 parameters)
   - Freeze neck layers if freeze_neck=True (PANet parameters)
   - Keep detection head trainable for new task
   - Print frozen/unfrozen layer counts
   - Return model with requires_grad set appropriately

5. **Anchor format verification**:
   - Check anchors are sorted by area (ascending)
   - Verify anchor aspect ratios are reasonable for faces (typically ~0.7-1.3)
   - Compare with COCO anchors to show difference (educational)
   - Warn if anchors are too extreme (<0.05 or >0.95 normalized)

6. **Command-line interface**:
   - `--model`: Path to model file or 'default' for new model
   - `--anchors`: Path to custom anchors file (default: yale_face_dataset/anchors.txt)
   - `--nc`: Number of classes (default: 1)
   - `--freeze-backbone`: Freeze backbone layers (default: False)
   - `--freeze-neck`: Freeze neck layers (default: False)
   - `--output`: Save configured model to file

7. **Integration with Phase 1**:
   - Load anchors from yale_face_dataset/anchors.txt generated in Phase 1
   - Validate anchor count matches expected 9 anchors
   - Print comparison: "Custom anchors vs COCO anchors" for educational value

Use argparse for CLI, torch for model operations, numpy for array operations, and yaml for configuration.</action>
  <verify>
    <automated>python scripts/configure_model.py --model default --anchors yale_face_dataset/anchors.txt --nc 1</automated>
  </verify>
  <done>configure_model.py successfully loads custom anchors, configures single-class detection, and sets up fine-tuning layers.</done>
</task>

<task type="auto">
  <name>Task 4: Create COCO pre-trained weights download script</name>
  <files>scripts/download_weights.py</files>
  <action>Create weights download script (scripts/download_weights.py) that retrieves COCO pre-trained weights:

1. **Core functions**:
   ```python
   def download_coco_weights(output_dir="output/model_weights/"):
       """Download COCO pre-trained weights for YOLOv4."""

   def verify_weights_compatibility(model_path, weights_path):
       """Verify weights are compatible with model architecture."""
   ```

2. **COCO weights download** (download_coco_weights):
   - Identify correct COCO weights URL from Tianxiaomo/pytorch-YOLOv4 repository
   - Download to output/model_weights/yolov4_coco_pretrained.pth
   - Use streaming download with progress bar (tqdm)
   - Verify MD5 checksum if available
   - Handle download errors (retry logic, network issues)
   - Create directory structure if it doesn't exist

3. **Weight compatibility verification** (verify_weights_compatibility):
   - Load model architecture
   - Attempt to load weights into model
   - Check for shape mismatches between model and weights
   - Report which layers loaded successfully
   - Return boolean: True if all layers compatible

4. **Weight loading function**:
   ```python
   def load_weights_to_model(model, weights_path):
       """Load pre-trained weights into model with compatibility checks."""
       state_dict = torch.load(weights_path, map_location='cpu')
       model_state_dict = model.state_dict()

       # Load compatible layers
       compatible_count = 0
       incompatible_count = 0
       for name, param in model_state_dict.items():
           if name in state_dict and state_dict[name].shape == param.shape:
               param.data.copy_(state_dict[name])
               compatible_count += 1
           else:
               incompatible_count += 1

       print(f"Loaded {compatible_count}/{len(model_state_dict)} layers successfully")
       return compatible_count, incompatible_count
   ```

5. **Command-line interface**:
   - `--output-dir`: Directory to save weights (default: output/model_weights/)
   - `--url`: Custom weights URL (optional, uses default COCO URL)
   - `--verify`: Verify weights after download
   - `--force`: Force re-download if weights already exist

6. **Error handling**:
   - Handle network timeouts and download failures
   - Verify file size (should be ~246MB for YOLOv4 COCO weights)
   - Clear error messages for corrupted downloads
   - Fallback to mirror URLs if primary fails

7. **Caching**:
   - Check if weights already exist before downloading
   - Skip download if file exists and --force not specified
   - Print message: "Using cached weights from [path]"

Use requests for HTTP downloads, tqdm for progress bars, hashlib for checksums, and torch for weight loading.</action>
  <verify>
    <automated>python scripts/download_weights.py --output-dir output/model_weights/ --verify</automated>
  </verify>
  <done>download_weights.py successfully downloads COCO pre-trained weights (~246MB) and verifies compatibility with model architecture.</done>
</task>

<task type="auto">
  <name>Task 5: Create comprehensive model validation script</name>
  <files>scripts/validate_model.py</files>
  <action>Create validation script (scripts/validate_model.py) that verifies all MOD requirements:

1. **Command-line interface** supporting:
   - `--verify-architecture`: Verify MOD-01 (YOLOv4 framework loaded with backbone/neck/head)
   - `--verify-anchors`: Verify MOD-02 (custom anchors loaded and configured)
   - `--verify-weights`: Verify MOD-03 (COCO weights loaded and compatible)
   - `--verify-finetuning`: Verify fine-tuning configuration (layer freezing)
   - `--all`: Run all validations
   - `--model-path`: Path to model file for validation

2. **Architecture verification** (--verify-architecture):
   - Import and load YOLOv4 model from pytorch-YOLOv4
   - Verify CSPDarknet53 backbone exists (check for 'backbone' in model modules)
   - Verify PANet neck exists (check for 'neck' in model modules)
   - Verify YOLO detection head exists (check for 'head' or detection layers)
   - Print component status: "✓ CSPDarknet53 backbone present"
   - Print total parameter count (should be ~64M)
   - Return exit code 0 if all components present

3. **Anchor verification** (--verify-anchors):
   - Load custom anchors from yale_face_dataset/anchors.txt
   - Verify format: 18 comma-separated values
   - Verify count: exactly 9 anchors
   - Verify all values are positive and in range [0, 1]
   - Verify anchors are sorted by area (ascending)
   - Check model configuration: anchors match loaded anchors
   - Print: "✓ Custom anchors loaded: 9 anchors for face detection"
   - Print sample anchors for verification: "Anchor 1: [0.12, 0.15], ..."
   - Return exit code 0 if all checks pass

4. **Weight verification** (--verify-weights):
   - Check if weights file exists: output/model_weights/yolov4_coco_pretrained.pth
   - Verify file size (~246MB for COCO weights)
   - Load weights without model: check state_dict structure
   - Verify weight keys match expected YOLOv4 architecture
   - Print: "✓ COCO weights loaded: 64.2M parameters"
   - Print loading status if model provided
   - Return exit code 0 if weights valid

5. **Fine-tuning verification** (--verify-finetuning):
   - Load model with configuration
   - Check which layers have requires_grad=True/False
   - Verify backbone/neck are frozen if configured
   - Verify detection head is trainable
   - Print: "✓ Fine-tuning configured: X layers frozen, Y layers trainable"
   - List frozen layers (backbone, neck, head)
   - Return exit code 0 if configuration matches expectations

6. **Integration verification** (--all):
   - Run all validations in sequence
   - Report summary: "✓ 4/4 validations passed" or "✗ 3/4 validations passed"
   - Provide clear error messages for failed validations
   - Exit with code 1 if any validation fails

7. **Output format**:
   - Clear, concise output with checkmarks (✓) and crosses (✗)
   - Progress indicators for multi-step validations
   - Summary line at end: "MOD-01: ✓ | MOD-02: ✓ | MOD-03: ✓"
   - Return exit code 0 for all success, 1 for any failure

Use argparse for CLI, torch for model operations, and sys for exit codes. Import functions from load_model.py, configure_model.py, and download_weights.py.</action>
  <verify>
    <automated>python scripts/validate_model.py --all</automated>
  </verify>
  <done>validate_model.py successfully verifies architecture, anchors, weights, and fine-tuning configuration with clear output.</done>
</task>

<task type="auto">
  <name>Task 6: Create unit tests for model loading and configuration</name>
  <files>scripts/test_model_loading.py</files>
  <action>Create unit tests for model loading and configuration (scripts/test_model_loading.py):

1. **Test fixture setup**:
   - Create sample anchors file (18 comma-separated values)
   - Define expected model parameters
   - Set up test model configuration

2. **test_model_load**:
   - Test that load_yolov4_model() creates model successfully
   - Test with nc=1 (face detection) and nc=80 (COCO classes)
   - Verify model is PyTorch Module instance
   - Verify model has expected attribute names
   - Test error handling for invalid nc value

3. **test_architecture_components**:
   - Test verify_backbone_neck_head() function
   - Verify CSPDarknet53 backbone detection
   - Verify PANet neck detection
   - Verify YOLO head detection
   - Test with incomplete model (missing components)

4. **test_anchor_loading**:
   - Test load_custom_anchors() function
   - Test with valid anchors.txt file
   - Verify returns 9 anchors as tuples and flat array
   - Test with invalid format (wrong number of values)
   - Test with negative values (should fail validation)
   - Test with unsorted anchors (should warn but load)

5. **test_single_class_configuration**:
   - Test configure_single_class() function
   - Verify nc=1 is set correctly
   - Verify custom anchors replace default anchors
   - Test model output shape (should be 1 class instead of 80)
   - Test anchor compatibility with model

6. **test_fine_tuning_setup**:
   - Test setup_fine_tuning() function
   - Test with freeze_backbone=True (backbone parameters should have requires_grad=False)
   - Test with freeze_neck=True (neck parameters should have requires_grad=False)
   - Test with both False (all parameters trainable)
   - Verify detection head remains trainable in all cases

7. **test_weight_loading**:
   - Test load_weights_to_model() function
   - Mock state_dict for testing
   - Verify compatible layers loaded correctly
   - Verify incompatible layers are skipped
   - Test shape mismatch handling

8. **Mock functions** where necessary:
   - Mock torch.load() for weight loading tests
   - Mock model.state_dict() for compatibility checks
   - Create minimal model fixture for architecture tests

Use pytest framework. Include clear docstrings. These tests ensure model loading and configuration work correctly before training.</action>
  <verify>
    <automated>pytest scripts/test_model_loading.py -v</automated>
  </verify>
  <done>Unit tests exist for model loading, architecture verification, anchor loading, single-class configuration, fine-tuning, and weight loading.</done>
</task>

<task type="auto">
  <name>Task 7: Create end-to-end integration test</name>
  <files>scripts/test_integration.py</files>
  <action>Create integration test (scripts/test_integration.py) that validates the complete MOD requirements workflow:

1. **Integration test scenario**:
   - Clone Tianxiaomo/pytorch-YOLOv4 framework
   - Load YOLOv4 model with nc=1
   - Configure model with custom anchors from Phase 1
   - Load COCO pre-trained weights
   - Set up fine-tuning configuration
   - Verify all components work together

2. **test_full_mod_workflow**:
   - Test: Framework installation → Model load → Anchor config → Weight load → Fine-tuning
   - Verify: No errors occur during any step
   - Verify: Model architecture is correct (backbone/neck/head present)
   - Verify: Custom anchors are loaded (9 anchors, correct format)
   - Verify: COCO weights load successfully (compatible layers)
   - Verify: Fine-tuning works (freezing/unfreezing layers)
   - Print success message: "✓ All MOD requirements satisfied"

3. **test_model_forward_pass**:
   - Create dummy input tensor (batch_size=1, channels=3, height=416, width=416)
   - Run model forward pass
   - Verify output shape is correct (batch_size, num_anchors, grid_h, grid_w, 6)
       - Where 6 = [x, y, w, h, conf, class]
   - Verify no NaN or Inf values in output

4. **test_phase1_integration**:
   - Load anchors from yale_face_dataset/anchors.txt (Phase 1 output)
   - Verify anchors are successfully loaded into model
   - Compare anchor dimensions to verify face-specific distribution
   - Print anchor statistics: mean, std, min, max

5. **Test outputs**:
   - Save integrated model to output/model_weights/yolov4_face_detection.pth
   - Save model summary to output/model_summary.txt
   - Save validation results to output/mod_validation_results.txt

Use pytest framework. Include clear docstrings. This test validates that all MOD requirements work together end-to-end.</action>
  <verify>
    <automated>pytest scripts/test_integration.py -v</automated>
  </verify>
  <done>Integration test successfully validates complete MOD workflow from framework installation to fine-tuning configuration.</done>
</task>

</tasks>

<verification>
Run comprehensive validation:
```bash
# Verify model architecture
python scripts/load_model.py --nc 1 --summary --verify

# Verify custom anchor configuration
python scripts/configure_model.py --model default --anchors yale_face_dataset/anchors.txt --nc 1

# Download and verify COCO weights
python scripts/download_weights.py --output-dir output/model_weights/ --verify

# Run all MOD validations
python scripts/validate_model.py --all

# Run unit tests
pytest scripts/test_model_loading.py -v

# Run integration test
pytest scripts/test_integration.py -v
```

All validations and tests should pass.
</verification>

<success_criteria>
- [ ] Tianxiaomo/pytorch-YOLOv4 repository cloned and installed successfully
- [ ] YOLOv4 model loads with CSPDarknet53 backbone, PANet neck, and YOLO detection head
- [ ] Model summary prints correct parameter count (~64M parameters)
- [ ] Custom anchors from Phase 1 load successfully into model configuration
- [ ] Model configured for single-class face detection (nc=1)
- [ ] COCO pre-trained weights downloaded (~246MB) and verified
- [ ] Weights load successfully into model with compatibility checks
- [ ] Fine-tuning configuration works (backbone/neck freezing options)
- [ ] All unit tests pass (model loading, anchor loading, configuration)
- [ ] Integration test passes (end-to-end MOD workflow)
- [ ] MOD-01, MOD-02, MOD-03 requirements satisfied
</success_criteria>

<output>
After completion, create `.planning/phases/02-model-architecture/02-SUMMARY.md`
</output>
