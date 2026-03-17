---
phase: 1
slug: dataset-preparation
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-16
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest + custom validation scripts |
| **Config file** | None (validation scripts in scripts/) |
| **Quick run command** | `python scripts/validate_format.py --sample 5` |
| **Full suite command** | `python scripts/validate_format.py --all` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run `python scripts/validate_format.py --quick`
- **After every plan wave:** Run `python scripts/validate_format.py --all`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 01-01-01 | 01 | 1 | DAT-01 | integration | `python scripts/validate_format.py --check-conversion` | ❌ W0 | ⬜ pending |
| 01-01-02 | 01 | 1 | DAT-02 | unit | `python scripts/test_anchor_generation.py` | ❌ W0 | ⬜ pending |
| 01-01-03 | 01 | 1 | DAT-03 | integration | `python scripts/validate_format.py --check-kfold` | ❌ W0 | ⬜ pending |
| 01-01-04 | 01 | 1 | DAT-04 | unit | `python scripts/validate_format.py --check-yaml` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `scripts/validate_format.py` — main validation script covering all DAT requirements
- [ ] `scripts/test_anchor_generation.py` — unit tests for k-means clustering
- [ ] `scripts/test_kfold_splitting.py` — unit tests for GroupKFold logic
- [ ] `tests/fixtures/sample_yale_images/` — sample Yale images with ground-truth annotations for testing

*If none: "Existing infrastructure covers all phase requirements."* — **NOT APPLICABLE: Wave 0 needs to be created**

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Visual verification of YOLO annotations on images | DAT-01 | Requires human judgment of bounding box alignment | 1. Run `python scripts/validate_format.py --visualize` 2. Review sample images with overlaid bounding boxes 3. Confirm boxes align with faces 4. Approve if alignment is acceptable |

*If none: "All phase behaviors have automated verification."*

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 30s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
