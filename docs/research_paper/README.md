# Research Paper Workspace

## Research title
**Drift-Aware PM2.5 Forecasting Under Sensor Outages: Evaluating Imputation and Retraining Strategies in Kathmandu**

## Research question
For 24-hour-ahead PM2.5 forecasting in Kathmandu under sensor outages and distribution shift, how do missing-data handling and model retraining policies jointly affect forecast quality, calibration, and computational cost?

## Purpose of the project
This workspace organizes materials for an evidence-grounded research manuscript based on the existing project in `E:\environmental-ai-research-platform`. The project is an offline, reproducibility-focused benchmark study (not an operational public-health advisory system) that evaluates causal imputation, controlled outage stress tests, retraining policies, and uncertainty calibration (raw quantiles, static split conformal, Adaptive Conformal Inference) for 24-hour-ahead PM2.5 forecasting using Kathmandu U.S. Diplomatic Post monitor data.

The purpose of this folder is to support manuscript development by Claude/human collaborators without missing files or duplicated work, while preserving research-integrity constraints.

## Current research status (as of 2026-12-22)
- **Completed (validation stage):** data audit, ingestion, leakage/chronology checks, Stage 1 baselines (2019 validation, both stations), Stage 8 pilot replay (Phora Durbar, validation), Phase 2 policy tuning (validation, both stations), and automated tests (12 passed in project verification record).
- **Preliminary only:** all reported empirical results are validation-split (2019) results. No final test-set performance claim is established.
- **Not completed:** multi-seed full validation, frozen configuration lock, single held-out 2020–2021 test evaluation, final significance/bootstrap reporting on test, and verified literature/citation pass.
- **Evidence package:** prepared for manuscript review (`research_paper_evidence.zip` and `evidence_package/TECHNICAL_EVIDENCE_REPORT.md`).

## Research integrity constraints (must be preserved)
- **Validation data is for model selection/tuning only.**
- **2020–2021 test data must not be used for tuning or selection.**
- **Descriptive inspection of 2020–2021 has already occurred and must be disclosed** in the manuscript; descriptive inspection is distinct from model-selection/test evaluation.
- **Do not classify missing records as confirmed sensor outages** unless supported by independent evidence; treat missingness as missing observations/gaps and use controlled outage injection only as a stress-test mechanism.
- **Keep the original PM2.5 validity rule unchanged** (`0 <= pm25 < 1000` µg/m³; invalid/sentinel values such as `-999` treated as invalid; missing preserved as NaN in processed data).
- **Do not invent results or citations.** Claims must be grounded in verified code, configs, audit outputs, and existing metrics.

## Folder / file description

### `drafts/`
Manuscript draft files intended for iterative writing.
- `section4_v0.1_provisional.md` — **NOT FOUND in workspace at organization time (2026-12-22).** Expected location reserved by this structure; no placeholder content was invented.
- `PAPER_DRAFT_v0.2.md` — **NOT FOUND in workspace at organization time (2026-12-22).** Expected location reserved by this structure; no placeholder content was invented.

*Status note:* if these drafts are provided later, place them here and update `version_history.md` with factual details.

### `evidence_package/`
Technical evidence copied/assembled for external manuscript review (no raw datasets, no virtual environment).
- `TECHNICAL_EVIDENCE_REPORT.md` — **technical evidence (verified from code/config/outputs).** Contains implementation details, dataset/experiment evidence, Embassy-vs-Phora RMSE investigation, unresolved claims, and code/config/documentation contradictions. This is the primary evidence summary for Claude.
- Supporting copied evidence files (source/config/metrics/audit JSON) are stored in subfolders within this package as prepared.

### `research_paper_evidence.zip`
ZIP archive of the evidence package for sharing/review. Contains copied evidence files and `TECHNICAL_EVIDENCE_REPORT.md`; excludes raw datasets and `.venv`.

### Planning/drafting support documents (existing in this folder)
These files were created during project inspection/planning and are **provisional planning materials** (not technical evidence and not final manuscript text):
- `paper_outline.md` — provisional paper outline.
- `introduction_draft.md` — provisional introduction draft.
- `research_objectives.md` — provisional objectives/RQ draft.
- `literature_review_plan.md` — provisional literature-review plan (no invented citations).
- `methodology_draft.md` — provisional methodology draft grounded in existing code/config.
- `unresolved_research_questions.md` — provisional list of unresolved questions/contradictions.

### `README.md`
This file. Describes workspace purpose, status, constraints, and file roles.

### `version_history.md`
Manuscript/document version log. Records only versions that actually exist and clearly labels planned versions.

## Which files are provisional vs. technical evidence
- **Technical evidence (verified/referenceable):** `evidence_package/TECHNICAL_EVIDENCE_REPORT.md`, files inside `evidence_package/` (copied source/config/metrics/audit JSON), and `research_paper_evidence.zip`.
- **Provisional planning/drafting materials:** `paper_outline.md`, `introduction_draft.md`, `research_objectives.md`, `literature_review_plan.md`, `methodology_draft.md`, `unresolved_research_questions.md`.
- **Manuscript drafts (versioned):** `drafts/section4_v0.1_provisional.md` and `drafts/PAPER_DRAFT_v0.2.md` were not found at organization time; if added later, they should be treated as provisional until evidence-verified.

## Next planned steps
1. Add/confirm the missing manuscript draft files (`section4_v0.1_provisional.md`, `PAPER_DRAFT_v0.2.md`) in `drafts/` if they exist elsewhere; do not recreate from memory.
2. Resolve documented configuration/documentation contradictions before manuscript claims are finalized (notably `test_end` in config vs actual data end 2021-03-13; keep original PM2.5 validity rule unchanged).
3. Finalize a pre-registered validation-only model-selection protocol (multi-seed, both stations, primary metric/tie-breakers).
4. Run multi-seed full validation (validation only) and lock configuration.
5. Perform a single frozen 2020–2021 test evaluation only after configuration lock; report with appropriate uncertainty/statistical comparisons.
6. Prepare evidence-verified manuscript v0.3 (planned, not yet completed) with verified citations and explicit disclosure of 2020–2021 descriptive inspection.
