---
phase: 4
slug: evaluation-metrics
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-03-16
---

# Phase 4 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 7.x |
| **Config file** | tests/pytest.ini (existing) |
| **Quick run command** | `pytest tests/ -k "eval" -v --tb=short` |
| **Full suite command** | `pytest tests/ -v --tb=short --cov=src --cov-report=html` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run `pytest tests/ -k "eval" -v --tb=short`
- **After every plan wave:** Run `pytest tests/ -v --tb=short --cov=src --cov-report=html`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 04-00-01 | 00 | 0 | EVAL-01 | unit | `pytest tests/test_evaluation.py::test_precision_recall_compute` | ❌ W0 | ⬜ pending |
| 04-01-01 | 01 | 1 | EVAL-01 | unit | `pytest tests/test_evaluation.py::test_precision_recall_compute` | ❌ W0 | ⬜ pending |
| 04-01-02 | 01 | 1 | EVAL-01 | unit | `pytest tests/test_evaluation.py::test_f1_score_compute` | ❌ W0 | ⬜ pending |
| 04-02-01 | 02 | 1 | EVAL-02 | unit | `pytest tests/test_evaluation.py::test_map_50_compute` | ❌ W0 | ⬜ pending |
| 04-02-02 | 02 | 1 | EVAL-02 | integration | `pytest tests/test_evaluation.py::test_map_with_coco_evaluator` | ❌ W0 | ⬜ pending |
| 04-02-03 | 02 | 1 | EVAL-02 | unit | `pytest tests/test_evaluation.py::test_kfold_map_aggregation` | ❌ W0 | ⬜ pending |
| 04-03-01 | 03 | 1 | EVAL-03 | unit | `pytest tests/test_evaluation.py::test_auc_compute` | ❌ W0 | ⬜ pending |
| 04-03-02 | 03 | 1 | EVAL-03 | unit | `pytest tests/test_evaluation.py::test_roc_curve_generation` | ❌ W0 | ⬜ pending |
| 04-04-01 | 04 | 1 | EVAL-04 | unit | `pytest tests/test_evaluation.py::test_confusion_matrix_compute` | ❌ W0 | ⬜ pending |
| 04-04-02 | 04 | 1 | EVAL-04 | unit | `pytest tests/test_evaluation.py::test_iou_matching` | ❌ W0 | ⬜ pending |
| 04-05-01 | 05 | 1 | EVAL-05 | unit | `pytest tests/test_evaluation.py::test_kfold_aggregation` | ❌ W0 | ⬜ pending |
| 04-05-02 | 05 | 1 | EVAL-05 | unit | `pytest tests/test_evaluation.py::test_confidence_intervals` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_evaluation.py` — stubs for EVAL-01, EVAL-02, EVAL-03, EVAL-04, EVAL-05
- [ ] `tests/conftest.py` — shared fixtures for evaluation tests (sample predictions, ground truth)
- [ ] pytest 7.x — verified in Phase 1

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Visual inspection of metric plots | EVAL-02, EVAL-03 | Human judgment of curve quality | Generate Precision-Recall and ROC curves, verify smooth curves, check for anomalies |
| K-Fold result interpretability | EVAL-05 | Domain expertise in statistical significance | Review aggregated metrics with confidence intervals, verify they align with model performance expectations |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 30s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
