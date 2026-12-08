# CDRPS Audit and Implementation Status

Audit date: 2026-12-08
Scope: current local worktree, including the follow-up consistency review.
Repository: `yourfavCHEFP/Construction-Delay-Risk-Prediction-System-CDRPS-`.

## Current executive summary

1. **Methodological validity: NOT READY.** The repository contains no verified construction-delay outcome. The app computes a dataset-relative synthetic composite, not a probability, measured outcome, or validated forecast.
2. **App claims: IMPROVED; reconstruction disabled.** Only upload analytics, PCA, descriptive clustering, and the synthetic composite are in the sidebar. The historical RandomForest reconstruction route is not a navigation option because its target was a legacy raw-mean composite, not the current normalized index.
3. **Reproducibility: PARTIAL.** Python and dependencies are pinned and local test commands pass. Clean-clone equivalence on other operating systems and a reproducible model rebuild are not established.
4. **Upload handling: IMPROVED.** Byte, extension, parsing, encoding, column, duplicate-header, empty-file, and sampling cases have validation. Excel archive-bomb protection, deployment-specific limits, and full hostile-input assurance are not established.
5. **Privacy/data rights: UNVERIFIED.** Survey consent, data provenance, de-identification, and permission to redistribute the tracked survey remain unresolved.
6. **Deployment/recruiter readiness: UNVERIFIED / NOT READY.** Local Streamlit startup is tested. The hosted app's source revision, retention behavior, and equivalence to this worktree are not verified. Do not claim predictive performance or recruiter readiness.

## Current composite definition

The authoritative code is `CDRPS/src/preparation/risk_pipeline.py`. For the retained numeric
columns, missing values are mean-imputed using column means from the currently analyzed
upload/sample. All-missing and constant columns are then removed. For each remaining column
`j`, the pipeline calculates:

```text
z_ij = (x_ij - min_j) / (max_j - min_j)
Delay_Risk_Index_i = (1 / p) * sum(z_ij for j = 1..p)
```

`min_j` and `max_j` are calculated from the same analyzed upload/sample. The output is a
0-1, dataset-relative **synthetic composite**, not a probability and not a measured
construction-delay outcome. It assumes higher input values mean higher reported delay
pressure. Identifier and common demographic fields are excluded by name. This direction,
feature schema, and weighting have not been validated against ground truth; values are
not directly comparable across different uploads or samples.

This formula is also stated in `app.py`, `README.md`, and the exploratory model-training
notebook. `tests/unit/test_risk_pipeline.py` checks the formula numerically, including
mean imputation and column-wise min-max scaling.

## Current runtime UI review

The sidebar exposes only:

- PCA Visualization
- Cluster Analysis
- Synthetic Composite Summary
- Raw Data

The “Composite Reconstruction Demonstration” is **not** a sidebar option and its former
route is now a disabled sentinel branch. The other old prediction/history/SHAP routes are
also disabled sentinel branches, not visible navigation choices. They are legacy code,
not supported user-facing functionality.

The reconstruction model metadata previously held MAE, RMSE, and R² from a legacy
raw-mean synthetic target. Those values have been removed from `CDRPS/models/metadata.json`.
The metadata now states that the artifact is not compatible with the current normalized
index and is disabled in the app. No performance metrics from that artifact should be
presented as current-index reconstruction or predictive performance.

## Finding status register

Status meanings: **RESOLVED** means the unsafe behavior or claim is removed from the
current app/documentation and has relevant verification; **PARTIAL** means a code
mitigation exists but a stated limitation remains; **UNVERIFIED** means evidence or
owner confirmation is absent.

| ID | Original finding | Current status and evidence | Verification | Remaining limitation |
|---|---|---|---|---|
| F01 | Prediction branding / claim vs reality | **RESOLVED in current app/docs.** `app.py`, `README.md`, and `ROADMAP.md` describe survey analytics and the composite; prediction routes are absent from navigation. | Runtime UI scan and Streamlit smoke test (see verification below). | Repository name, old notebooks, and legacy package symbols still include prediction terminology; no real outcome exists. |
| F02 | Delay Risk Index definition | **PARTIAL.** Formula is now explicit min-max normalization followed by row mean in `risk_pipeline.py`, README, app, notebook, and this report. | Formula unit test in `tests/unit/test_risk_pipeline.py`. | Direction, included numeric factors, and equal weighting are not domain-validated; score is dataset-relative. |
| F03 | Circular synthetic target / model metrics | **RESOLVED for current UI claims.** Old MAE/RMSE/R² were removed from model metadata; current-incompatible historical artifact is disabled in navigation. | Metadata test in `tests/unit/test_risk_pipeline.py`; metadata JSON inspection. | Model artifact still exists and was trained on a legacy synthetic target; no real outcome or valid predictive metrics. |
| F04 | Identifier/demographic and scale inclusion | **PARTIAL.** Pipeline excludes listed respondent, demographic, PC, and cluster-like names. | Inclusion/exclusion assertions in `tests/unit/test_risk_pipeline.py`. | Name-based exclusion is not a reviewed data dictionary; other numeric coded/mixed-scale columns may remain. |
| F05 | Missing-value semantics | **RESOLVED in core pipeline.** Imputation occurs before normalization; imputed values feed the index and PCA. | Exact formula/imputation unit test. | Mean imputation can affect the empirical distributions and is not a domain-validated missingness strategy. |
| F06 | PCA interpretation | **RESOLVED for visibility.** App displays per-component and cumulative explained variance and calls PCA descriptive. | Core pipeline test plus Streamlit smoke test. | Explained variance is upload/sample-specific and does not establish domain validity. |
| F07 | Fixed K=4 / cluster stability | **PARTIAL.** Pipeline selects candidate k by silhouette with fixed random seed and `n_init=20`; group labels are descriptive. | Determinism test in `tests/unit/test_risk_pipeline.py`. | No bootstrap or across-seed stability report; silhouette selection is not domain justification. |
| F08 | Dependency/model reproducibility | **PARTIAL.** Runtime/dev dependencies and Python 3.11 are pinned; model artifacts were re-saved under scikit-learn 1.9.1. | Local full/integration tests. | Model was not retrained against the current formula; clean-clone validation across OS and artifact rebuild are unverified. |
| F09 | CI coverage configuration | **PARTIAL.** pytest-cov is pinned and both requested local test selectors pass. | Coverage and integration commands below. | Hosted CI workflow was not run in this review; no CI app-smoke job is confirmed. |
| F10 | Survey privacy/consent | **UNVERIFIED.** Raw and processed survey files remain tracked. | No consent evidence available. | Data-owner consent, anonymization approval, and redistribution rights are required. |
| F11 | Upload validation/resource controls | **PARTIAL.** `file_loader.py` enforces 200MB app-level byte limit, supported extension, parser errors, empty data, duplicate headers, and 500-column limit; app provides encoding choice. | `tests/integration/test_file_loader.py`, complete suite. | File signatures, XLSX archive-bomb limits, decompressed-size limits, and host-side limits are not verified. |
| F12 | Empty/all-missing/constant/text-only inputs | **RESOLVED for tested cases.** Pipeline returns actionable errors or reports/drops all-missing and constant features. | `tests/unit/test_risk_pipeline.py`. | No exhaustive fuzzing of malformed files. |
| F13 | 5000-row sample disclosure | **RESOLVED.** App warns with source and sampled row counts; pipeline sampling is deterministic and recorded. | 5000-row unit test; app code inspection. | The app loads/parses the full upload before sampling, so memory cost still depends on input size. |
| F14 | Upload caching/privacy | **PARTIAL.** Raw upload parsing/encoding functions are not decorated with `st.cache_data`; README states host retention is deployment-dependent. | App code inspection. | Streamlit-host retention, backups, logs, and deletion are **UNVERIFIED**. |
| F15 | Confidence/probability and SHAP claims | **RESOLVED in visible navigation.** Legacy SHAP/history pages are disabled; the reconstruction route is not offered. | Runtime navigation scan. | Legacy helpers/imports and hidden branch code remain; they must not be interpreted as probability or current-model explanation. |
| F16 | Arbitrary 2.0/3.5 thresholds | **RESOLVED in current summary page.** The synthetic summary has no high/medium/low cutoff. | Runtime UI scan. | Legacy classification helper remains outside visible navigation; thresholds have no domain validation. |
| F17 | Respondent vs project unit | **PARTIAL.** README and app warn that uploaded records may be respondents, not projects. | Documentation and UI inspection. | Actual survey unit, sampling frame, and project linkage are **UNVERIFIED**. |
| F18 | Duplicate app/notebook logic | **PARTIAL.** Root runtime app calls the package pipeline; notebook app is not linked into runtime and notebooks are marked exploratory. | App import/code inspection; notebook JSON validation. | Old notebook and static app logic remains and may drift if executed independently. |
| F19 | Placeholder-heavy package | **PARTIAL.** Core runtime does not route through most API/analytics placeholder modules. | Import/code inspection. | Placeholder modules remain in repository and need separate curation. |
| F20 | Generated/IDE repository artifacts | **PARTIAL.** `.gitignore` covers local caches and IDE artifacts. Current status contains a staged deletion of `.coverage`, preserved unchanged during this review. | Initial/final git status. | Staged deletion intent is not known; it was not staged/unstaged or restored here. Other pre-existing worktree edits were preserved. |
| F21 | Documentation claims/setup | **PARTIAL.** README describes capability, formula, limitations, and macOS/Linux/Windows setup; audit summary is aligned to current code. | README/app scan; tests and startup below. | Setup has not been executed on Linux or Windows in this review; data provenance is unresolved. |
| F22 | Software vs data license | **UNVERIFIED.** README distinguishes software MIT license from data rights. | Documentation inspection. | Survey data permission/license requires owner confirmation. |

## Implementation verification record

| Completed item | Files and behavior | Verification command/result | Remaining limitation |
|---|---|---|---|
| Synthetic score truthfulness and formula | `app.py`, `README.md`, `CDRPS/src/preparation/risk_pipeline.py`, `CDRPS/notebooks/model_training.ipynb`, `CDRPS/models/metadata.json`; formula, data-relative bounds, imputation, exclusions, no ground-truth status documented. | `python3 -m pytest -q tests/unit/test_risk_pipeline.py` — run during this final review; result recorded below after full verification. | Direction and input schema not domain-validated. |
| Historical model metric removal | `CDRPS/models/metadata.json`, `CDRPS/models/version.json`; stale raw-mean MAE/RMSE/R² removed and artifact marked disabled/incompatible. | Metadata assertion in `tests/unit/test_risk_pipeline.py`; full suite below. | Binary artifact still exists; metadata documents it as historical only. |
| Model reconstruction not exposed | `app.py`; sidebar offers four descriptive analytics pages only. Reconstruction branch uses a disabled sentinel and is absent from page authorization/navigation. | Code/runtime UI scan and local HTTP smoke check below. | Legacy code remains unreachable through the normal page selector. |
| Formula and core edge cases | `tests/unit/test_risk_pipeline.py`; exact formula, imputation, identifiers/demographics, empty/all-missing/constant, duplicates, sample limit, PCA variance, cluster determinism, metadata no-metrics. | Full and coverage test outputs below. | Tests verify computation, not scientific validity. |
| Reproducibility/CI setup | `.python-version`, `requirements.txt`, `requirements-dev.txt`, `.github/workflows/ci.yml`. | Unit-coverage and integration commands below. | Remote CI and non-macOS platforms not run. |

## Verification commands and actual results

Results from the latest completed run in this review:

- `python3 -m pytest -q` — **45 passed, 1 warning, 5.70s**. Output included a pandas
  `Pandas4Warning` in `schema_validator.py`; pytest-asyncio also emitted a fixture-loop
  deprecation notice before collection.
- `python3 -m pytest -m "not integration" --cov=CDRPS --cov-report=term-missing` —
  **40 passed, 5 deselected, 73% total package coverage, 1 warning, 6.07s**. Same
  pandas warning and pytest-asyncio deprecation notice.
- `python3 -m pytest -m integration` — **5 passed, 40 deselected, 2.75s**. Pytest-asyncio
  emitted the fixture-loop deprecation notice.
- `python3 -m streamlit run app.py --server.headless=true --server.port=8501` —
  process started. `curl -I --max-time 15 http://localhost:8501` returned
  **HTTP/1.1 200 OK** (response timestamp 2026-12-08 16:22:50 UTC). The server was then stopped.
- Metadata inspection confirmed `"metrics"` is absent,
  `artifact_enabled_in_app` is `false`, and `artifact_current_index_compatible` is
  `false`.
- Runtime UI scan confirmed sidebar choices are only PCA Visualization, Cluster
  Analysis, Synthetic Composite Summary, and Raw Data. Legacy model/history/SHAP
  branches remain in source under disabled sentinel page values and are not selectable
  from the sidebar; they are not claimed as visible UI.
- All notebook JSON parsed successfully after the documentation update.

## Phased plan status

1. **Honesty and validity — PARTIAL.** Runtime claims and score formula are clarified; genuine outcome validation is blocked by lack of a real label.
2. **Reproducibility — PARTIAL.** Dependencies and Python pinned; local checks only. Cross-platform clean-clone and model-rebuild reproducibility remain unverified.
3. **Methodology — PARTIAL.** Central preprocessing, formula, PCA variance, deterministic silhouette selection, and tests exist. Feature ontology, risk direction, cluster stability, and real-label validation remain open.
4. **App robustness — PARTIAL.** Main invalid inputs and sampling are handled, but decompression/security limits and host retention are unresolved.
5. **Tests/CI — PARTIAL.** Local requested commands are being rerun; hosted workflow and UI automation are not established.
6. **Documentation — PARTIAL.** Claims/formula/setup documented; provenance, consent, full notebook reproducibility, and screenshots/deployment source remain unverified.
7. **Cleanup — PARTIAL.** Runtime-focused UI is isolated; placeholders, duplicate exploratory apps, and historical artifacts remain.

## Definition of done

- [x] Current README/app claims do not present the composite as validated prediction.
- [x] Exact dataset-relative min-max formula, mean imputation, exclusions, and limitations are documented.
- [x] Formula and key pipeline edge cases are unit-tested without asserting undocumented target performance.
- [x] Historical model metrics are removed from metadata; legacy model is marked incompatible and disabled in the app.
- [x] Prediction/history/SHAP routes are absent from visible navigation.
- [x] PCA variance and descriptive cluster limitations are visible.
- [x] Pinned dependency setup and CI test selectors are present.
- [ ] Survey consent, privacy approval, provenance, and redistribution rights — **UNVERIFIED**.
- [ ] Real construction-delay label and held-out validation — **UNVERIFIED**.
- [ ] Streamlit deployment revision and host upload retention — **UNVERIFIED**.
- [ ] Linux/Windows clean-clone installation and app startup — **UNVERIFIED**.
- [ ] Full clean-environment notebook execution — **UNVERIFIED**.
- [ ] Recruiter readiness — **NOT READY / UNVERIFIED**.

## Remaining recruiter-blocking items

Do not claim real construction-delay prediction, validated performance, calibrated
probability/confidence, or project-level risk. These require a real outcome label,
documented provenance and respondent/project linkage, data-owner privacy/consent approval,
leakage review, held-out validation, and appropriate calibration. The public survey-data
rights and live-demo/source equivalence remain unresolved.

## Explicitly UNVERIFIED

- Respondent consent, privacy approval, anonymization, and survey redistribution rights.
- Collection source, time period, geography, population, sample frame, and survey ownership.
- Existence of measured construction-delay outcomes or project identifiers.
- Hosted Streamlit source revision, deployment configuration, host retention, and deletion behavior.
- Linux/Windows clean-clone setup and live deployment equivalence.
- End-to-end reproducibility of exploratory notebooks.
- Intent behind the pre-existing staged `.coverage` deletion. This review preserved it.
