---
phase: 5
slug: inference-visualization
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-17
---

# Phase 5 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.0.2 |
| **Config file** | none (uses pytest defaults) |
| **Quick run command** | `python -m pytest tests/test_inference.py tests/test_visualization.py -x -q` |
| **Full suite command** | `python -m pytest tests/ -v` |
| **Estimated runtime** | ~15 seconds |

---

## Sampling Rate

- **After every task commit:** Run `python -m pytest tests/test_inference.py tests/test_visualization.py -x -q`
- **After every plan wave:** Run `python -m pytest tests/ -v`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 15 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 05-00-01 | 00 | 0 | INF-01 | unit | `python -m pytest tests/test_inference.py::test_run_inference -x` | ❌ W0 | ⬜ pending |
| 05-00-02 | 00 | 0 | INF-02 | unit | `python -m pytest tests/test_inference.py::test_nms_application -x` | ❌ W0 | ⬜ pending |
| 05-00-03 | 00 | 0 | INF-03 | unit | `python -m pytest tests/test_visualization.py::test_plot_loss_curves -x` | ❌ W0 | ⬜ pending |
| 05-00-04 | 00 | 0 | INF-04 | unit | `python -m pytest tests/test_visualization.py::test_plot_pr_curve -x` | ❌ W0 | ⬜ pending |
| 05-00-05 | 00 | 0 | INF-05 | unit | `python -m pytest tests/test_visualization.py::test_plot_roc_curve -x` | ❌ W0 | ⬜ pending |
| 05-00-06 | 00 | 0 | INF-06 | unit | `python -m pytest tests/test_visualization.py::test_draw_detections -x` | ❌ W0 | ⬜ pending |
| 05-01-01 | 01 | 1 | INF-01 | unit | `python -m pytest tests/test_inference.py::test_run_inference -x` | ❌ W0 | ⬜ pending |
| 05-01-02 | 01 | 1 | INF-02 | unit | `python -m pytest tests/test_inference.py::test_nms_application -x` | ❌ W0 | ⬜ pending |
| 05-02-01 | 02 | 2 | INF-03 | unit | `python -m pytest tests/test_visualization.py::test_plot_loss_curves -x` | ❌ W0 | ⬜ pending |
| 05-03-01 | 03 | 3 | INF-04 | unit | `python -m pytest tests/test_visualization.py::test_plot_pr_curve -x` | ❌ W0 | ⬜ pending |
| 05-03-02 | 03 | 3 | INF-05 | unit | `python -m pytest tests/test_visualization.py::test_plot_roc_curve -x` | ❌ W0 | ⬜ pending |
| 05-03-03 | 03 | 3 | INF-06 | unit | `python -m pytest tests/test_visualization.py::test_draw_detections -x` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_inference.py` — stubs for INF-01, INF-02 (inference pipeline and NMS tests)
- [ ] `tests/test_visualization.py` — stubs for INF-03, INF-04, INF-05, INF-06 (all visualization tests)
- [ ] Add Phase 5 fixtures to `tests/conftest.py` (sample training history, sample detections, sample images)

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Visual quality of detection overlays | INF-06 | Subjective visual quality assessment | Open saved images, verify boxes align with faces, text is readable |
| Plot readability and aesthetics | INF-03, INF-04, INF-05 | Visual judgment of chart quality | Open saved PNG files, verify labels, colors, and layout are professional |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 15s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
