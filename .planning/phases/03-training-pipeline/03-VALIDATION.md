---
phase: 3
slug: training-pipeline
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-16
---

# Phase 3 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 7.0+ |
| **Config file** | pytest.ini (if present) or default pytest config |
| **Quick run command** | `pytest tests/test_training.py -v -x` |
| **Full suite command** | `pytest tests/test_training.py -v` |
| **Estimated runtime** | ~60 seconds |

---

## Sampling Rate

- **After every task commit:** Run `pytest tests/test_training.py -v -x`
- **After every plan wave:** Run `pytest tests/ -v` (full test suite)
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 60 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 03-01-01 | 01 | 1 | TRN-01 | unit | `pytest tests/test_training.py::TestTRN01_Hyperparameters -x` | ❌ W0 | ⬜ pending |
| 03-01-02 | 01 | 1 | TRN-01 | unit | `pytest tests/test_training.py::TestTRN01_Hyperparameters -x` | ❌ W0 | ⬜ pending |
| 03-02-01 | 02 | 2 | TRN-02, TRN-03 | unit | `pytest tests/test_training.py::TestTRN02_CIoULoss -x` | ❌ W0 | ⬜ pending |
| 03-02-02 | 02 | 2 | TRN-02, TRN-03 | unit | `pytest tests/test_training.py::TestTRN02_CIoULoss -x` | ❌ W0 | ⬜ pending |
| 03-03-01 | 03 | 3 | TRN-04, TRN-05 | integration | `pytest tests/test_training.py::TestTRN04_Checkpointing -x` | ❌ W0 | ⬜ pending |
| 03-03-02 | 03 | 3 | TRN-04, TRN-05 | integration | `pytest tests/test_training.py::TestTRN05_EarlyStopping -x` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_training.py` — stubs for TRN-01, TRN-02, TRN-03, TRN-04, TRN-05
- [ ] `tests/conftest.py` — shared fixtures for training tests
- [ ] Framework install: `pip install pytest pytest-cov` — already present in project

*Wave 0 will create the test infrastructure files marked as ❌ W0 above.*

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Google Drive checkpoint persistence (requires OAuth) | TRN-04 | PyDrive requires real Google credentials for OAuth flow | 1. Mount Google Drive in Colab with `drive.mount('/content/drive')` 2. Run training with checkpointing enabled 3. Verify checkpoints appear in Drive folder 4. Resume training from checkpoint to confirm persistence |

*All other behaviors have automated verification through pytest.*

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 60s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending

---

*Created: 2026-03-16*
