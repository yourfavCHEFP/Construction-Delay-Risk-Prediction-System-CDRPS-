# Construction Delay Survey Analytics and Risk-Index Dashboard

This project is a Streamlit survey analytics dashboard. It performs descriptive PCA,
KMeans clustering, and a synthetic composite "Delay Risk Index" from uploaded numeric
survey fields.

## What this project does

- Loads CSV, XLSX, and XLS uploads with explicit byte and column limits.
- Filters identifiers and respondent-demographic fields.
- Mean-imputes missing values, drops all-missing and constant columns, and scales features.
- Computes a 0-1 composite score by min-max normalizing each retained numeric feature
  and taking its mean, assuming higher values indicate higher reported delay pressure.
- Fits a two-component PCA and reports cumulative explained variance.
- Fits reproducible KMeans, selects a candidate cluster count with silhouette scores,
  and displays descriptive cluster groups rather than validated risk categories.
- Provides an optional packaged-model reconstruction demo. That demo reconstructs the
  synthetic composite and is not construction-delay prediction.

## What this project does not do

- It has no real construction-delay outcome label.
- It has no ground-truth validation, held-out delay forecast, calibrated probability,
  validated accuracy, or supported 2.0/3.5 risk thresholds.
- It does not establish that respondents represent projects or that clusters represent
  objective delay severity.
- SHAP values and model-agreement scores explain or reconstruct the packaged model;
  they are not calibrated delay probabilities or ground-truth validation.

## Unit of analysis and data status

The committed files appear to contain survey respondents or organizations, not a clear
project-level outcome table. The public survey has no verified consent, provenance,
collection date, geography, or de-identification documentation in the repository.
Do not distribute or reuse identifiable respondent data until those rights are reviewed.

The commit includes raw and processed survey artifacts. Their privacy and exact
provenance are UNVERIFIED. Public use of the software does not grant rights to that
data or imply respondent consent. MIT licensing in [LICENSE](LICENSE) applies to
software unless separately stated; it does not establish survey-data rights.

## Method summary

The authoritative implementation is
`CDRPS/src/preparation/risk_pipeline.py`. It explicitly excludes respondent identifiers
and common demographic fields, drops all-missing and constant columns, imputes remaining
numeric missing values, normalizes each retained feature to 0-1, and computes the
synthetic composite. The app uses the same module for PCA, clusters, and index values.

The index direction is higher-value-equals-higher-reported-pressure only. There is no
domain study establishing that direction or proving the equal-mean weighting. The
composite can change when columns or scales change and must not be compared across
different files as an absolute score.

## Delay Risk Index formula

For a retained numeric column `j`, missing values are first mean-imputed in the shared
analysis matrix. The imputed value is `x_ij`. It is normalized as:

```text
z_ij = (x_ij - min_j) / (max_j - min_j)
```

Constant columns are removed before normalization. The synthetic composite is then:

```text
Delay_Risk_Index_i = (1 / p) * sum(z_ij for j = 1..p)
```

Thus the result is a 0-1 composite of retained columns. It assumes that higher values
indicate higher reported delay pressure. Respondent identifiers and demographic fields
are excluded by name. Imputation means and min/max bounds are calculated from the
current analyzed upload (or sample), so values are dataset-relative and not directly
comparable across uploads. This score is not a probability, measured construction-delay
outcome, or forecast, and it has not been validated against ground truth.

The packaged RandomForest artifact is a historical reconstruction trained against a
legacy raw-mean synthetic target. It is not compatible with the current normalized
index and is disabled in the app. Its former MAE/RMSE/R² values have been removed from
metadata because they are neither current-index metrics nor predictive performance.

## Setup

Supported Python: 3.11. A `.python-version` file is provided.

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m streamlit run app.py
```

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m streamlit run app.py
```

Windows batch and PowerShell launchers are also available:

```powershell
.\run_streamlit.bat
```

```powershell
.\run_streamlit.ps1
```

## Tests

```bash
python -m pytest -m "not integration"
python -m pytest -m integration
python -m pytest --cov=CDRPS --cov-report=term-missing
```

## Upload limits and privacy

- Maximum application upload: 200 MB.
- Maximum columns: 500.
- More than 5000 rows is visibly sampled to 5000 rows; the app does not present that
  as full-file analysis.
- Raw survey files should not be uploaded unless the collector and host are authorized
  to process them. Uploaded bytes are not cached by the app; Streamlit's host platform
  retention behavior remains deployment-dependent and UNVERIFIED.

## Screenshots and demo status

The live Streamlit deployment may sleep outside use. No screenshot or hosted revision
is claimed to prove model validation. Verify the source revision and local behavior
before sharing demo output.

## Repository layout

- `app.py`: Streamlit application.
- `CDRPS/src/preparation/risk_pipeline.py`: authoritative preprocessing and composite pipeline.
- `CDRPS/src/ingestion/file_loader.py`: upload bytes and parser validation.
- `CDRPS/models/`: packaged reconstruction model and metadata.
- `tests/`: unit and integration tests.

See [ROADMAP.md](ROADMAP.md) for planned work and [CONTRIBUTING.md](CONTRIBUTING.md)
for contribution guidance.
