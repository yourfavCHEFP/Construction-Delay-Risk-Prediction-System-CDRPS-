"""
Risk Pipeline - single authoritative preprocessing and composite-index implementation.

This module is the single source of truth for:

- numeric-column inclusion / exclusion rules,
- missing-value imputation,
- constant and all-missing column handling,
- PCA dimensionality reduction (with explained-variance reporting),
- KMeans clustering (silhouette-selected k and fixed seed),
- the composite Delay_Risk_Index score.

IMPORTANT - what Delay_Risk_Index is and is not:

Delay_Risk_Index is a SYNTHETIC COMPOSITE SCORE, not a probability or a measured
construction-delay outcome. Missing values are mean-imputed. Each included numeric
column j is then min-max normalized on the imputed matrix:

    z_ij = (x_ij - min_j) / (max_j - min_j)

The composite is the row mean of those normalized values:

    Delay_Risk_Index_i = mean_j(z_ij)

Constant columns are removed, so max_j != min_j for retained columns. Every
retained value is assumed to be coded so that higher values indicate higher reported
delay pressure. Identifier and demographic columns are excluded by name. The composite
has not been validated against ground-truth construction-delay data and must not be
presented as a forecast or calibrated probability. Minima, maxima, and imputation means
are calculated from the current analyzed upload/sample; therefore the score is
dataset-relative and not directly comparable across different uploads or samples.

Risk direction: every included column is treated as "higher = more risk". Identifier
and respondent-demographic columns are excluded by name so they never enter the
composite score, PCA, clustering, or the model feature matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Columns that identify a respondent or describe respondent demographics rather
# than project delay factors. Matched case-insensitively on the stripped name.
EXCLUDED_COLUMN_PATTERNS: List[str] = [
    "respondent number",
    "respondent id",
    "respondent information",
    "respondant information",  # common misspelling present in the survey data
    "respondant",
    "respondent",
    "qualification",
    "designation",
    "organization",
    "location",
    "gender",
    "age",
    "experience",
    "name",
    "email",
    "phone",
    "pc1",
    "pc2",
    "cluster",
]

# The synthetic composite index. Higher values mean higher *reported* delay
# pressure only; this is not a delay probability or measured outcome.
RISK_INDEX_COLUMN = "Delay_Risk_Index"

RANDOM_SEED = 42
N_PCA_COMPONENTS = 2


class RiskPipelineError(ValueError):
    """Raised for user-actionable input problems (bad upload, degenerate data)."""


@dataclass
class RiskPipelineResult:
    """Processed frame plus the metadata the dashboard must surface."""

    df: pd.DataFrame
    included_columns: List[str] = field(default_factory=list)
    excluded_columns: List[str] = field(default_factory=list)
    all_missing_columns: List[str] = field(default_factory=list)
    constant_columns: List[str] = field(default_factory=list)
    pca_explained_variance_ratio: List[float] = field(default_factory=list)
    pca_cumulative_variance: float = 0.0
    n_clusters: int = 0
    cluster_k_selection: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)


def is_excluded_column(column_name: str) -> bool:
    """Return True if the column is an identifier/demographic column."""
    normalized = str(column_name).strip().lower()
    return any(normalized.startswith(pattern) for pattern in EXCLUDED_COLUMN_PATTERNS)


def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy where columns with at least one numeric-like value are converted."""
    out = df.copy()
    for column in out.columns:
        if pd.api.types.is_numeric_dtype(out[column]):
            continue
        converted = pd.to_numeric(out[column], errors="coerce")
        if converted.notna().any() or out[column].isna().all():
            out[column] = converted
    return out


def select_k_with_silhouette(
    X: pd.DataFrame,
    *,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Select a reproducible cluster count from silhouette scores."""
    n_rows = len(X)
    candidates = list(range(2, min(6, n_rows)))
    if len(candidates) == 0:
        return {"selected_k": 1, "silhouette_by_k": {}, "note": "Too few rows for KMeans."}

    scores: Dict[int, float] = {}
    for k in candidates:
        if k >= n_rows:
            continue
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = model.fit_predict(X)
        scores[k] = float(silhouette_score(X, labels))

    if not scores:
        return {"selected_k": 1, "silhouette_by_k": {}, "note": "Too few rows for KMeans."}
    selected = max(scores, key=scores.get)
    return {
        "selected_k": selected,
        "silhouette_by_k": scores,
        "note": "K selected by the largest silhouette score among k=2..5.",
    }


def select_feature_columns(numeric_df: pd.DataFrame) -> tuple:
    """Split numeric columns into analytic features and excluded identifier columns.

    Returns (features, included_names, excluded_names).
    """
    included: List[str] = []
    excluded: List[str] = []
    for column in numeric_df.columns:
        if is_excluded_column(column):
            excluded.append(column)
        else:
            included.append(column)
    return numeric_df.loc[:, included], included, excluded


def run_risk_pipeline(
    df: pd.DataFrame,
    *,
    n_clusters: Optional[int] = None,
    random_state: int = RANDOM_SEED,
    sample_rows: Optional[int] = None,
    sample_seed: int = RANDOM_SEED,
) -> RiskPipelineResult:
    """Run the authoritative preprocessing + composite-index pipeline.

    Steps, in order:

    1. Optionally sample rows (with the row count reported back in notes).
    2. Coerce numeric-like columns; reject files with no usable numeric columns.
    3. Exclude identifier/demographic columns.
    4. Report and drop all-missing numeric columns.
    5. Mean-impute remaining missing values (the same matrix feeds PCA and index).
    6. Report and drop constant columns; require >= 2 non-constant features.
    7. Standard-scale, fit 2-component PCA (variance reported).
    8. Fit KMeans with a fixed seed.
    9. Compute Delay_Risk_Index after mean imputation and per-column min-max
       normalization: z_ij=(x_ij-min_j)/(max_j-min_j), then mean_j(z_ij).
       This is a dataset-relative 0-1 synthetic composite, not a probability or
       measured outcome; imputation means and min/max bounds are upload-specific.

    Raises RiskPipelineError with an actionable message for degenerate input.
    """
    if df is None or df.empty:
        raise RiskPipelineError(
            "The uploaded file contains no rows. Add at least one data row and re-upload."
        )
    if len(df.columns) != len(set(str(c) for c in df.columns)):
        raise RiskPipelineError(
            "The uploaded file contains duplicate column names. Rename duplicate headers and re-upload."
        )

    notes: List[str] = []
    if sample_rows is not None and len(df) > sample_rows:
        df = df.sample(sample_rows, random_state=sample_seed)
        notes.append(
            "Only a random sample of " + str(sample_rows) + " rows was analyzed; "
            "the original file contained more rows."
        )

    numeric_df = coerce_numeric(df)
    numeric_all = numeric_df.select_dtypes(include=["number"])
    if numeric_all.empty:
        raise RiskPipelineError(
            "The uploaded file does not contain any numeric columns to analyze. "
            "Numeric survey ratings (for example 1-5 Likert values) are required."
        )

    features, included, excluded = select_feature_columns(numeric_all)
    if not included:
        raise RiskPipelineError(
            "Every numeric column in the file matched an identifier or demographic "
            "exclusion rule, so no analytic features remain. "
            "Excluded columns: " + str(excluded) + "."
        )

    all_missing = [c for c in included if features[c].notna().sum() == 0]
    if all_missing:
        features = features.drop(columns=all_missing)
        included = [c for c in included if c not in all_missing]

    imputer = SimpleImputer(strategy="mean")
    X_imputed = imputer.fit_transform(features.to_numpy(dtype=float))

    non_constant = X_imputed.var(axis=0) > 0
    constant = [features.columns[i] for i in range(features.shape[1]) if not non_constant[i]]
    if constant:
        X_imputed = X_imputed[:, non_constant]
        included = [c for c in included if c not in constant]

    if len(included) < 2:
        raise RiskPipelineError(
            "At least two non-constant numeric feature columns are required. "
            "Constant or all-missing columns were removed: "
            "all-missing=" + str(all_missing) + ", constant=" + str(constant) + ". "
            "Provide more varied numeric survey data."
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    pca = PCA(n_components=min(N_PCA_COMPONENTS, X_scaled.shape[1]))
    pca_components = pca.fit_transform(X_scaled)
    evr = [float(v) for v in pca.explained_variance_ratio_]

    out_df = df.copy()
    for i in range(pca_components.shape[1]):
        out_df["PC" + str(i + 1)] = pca_components[:, i]

    k_selection = (
        {"selected_k": n_clusters, "silhouette_by_k": {}, "note": "K supplied explicitly."}
        if n_clusters is not None
        else select_k_with_silhouette(pd.DataFrame(pca_components), random_state=random_state)
    )
    n_clusters = int(k_selection["selected_k"])
    if n_clusters < 2:
        out_df["Cluster"] = 0
        cluster_meta = k_selection
    else:
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
        labels = kmeans.fit_predict(pca_components)
        out_df["Cluster"] = labels
        cluster_meta = k_selection

    # Cluster labels are descriptive group numbers, never objective risk labels.
    cluster_means = (
        pd.DataFrame({"Cluster": out_df["Cluster"], "Index": X_imputed.mean(axis=1)})
        .groupby("Cluster")["Index"]
        .mean()
        .sort_values()
    )
    ranked = {cluster: f"Descriptive group {rank}" for rank, cluster in enumerate(cluster_means.index, start=1)}
    out_df["Cluster"] = out_df["Cluster"].map(ranked)

    # Composite index from per-column min-max normalization. This avoids one
    # column with large units dominating columns measured on a smaller scale.
    feature_min = X_imputed.min(axis=0)
    feature_range = X_imputed.max(axis=0) - feature_min
    feature_range[feature_range == 0] = 1.0
    normalized = (X_imputed - feature_min) / feature_range
    out_df[RISK_INDEX_COLUMN] = normalized.mean(axis=1)

    if n_clusters > 1 and len(pca_components) >= n_clusters:
        inertia_by_k = {}
        max_k = min(6, len(pca_components))
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
            inertia_by_k[k] = float(km.fit(pca_components).inertia_)
        cluster_meta = dict(cluster_meta)
        cluster_meta["inertia_by_k"] = inertia_by_k

    return RiskPipelineResult(
        df=out_df,
        included_columns=list(included),
        excluded_columns=excluded,
        all_missing_columns=all_missing,
        constant_columns=constant,
        pca_explained_variance_ratio=evr,
        pca_cumulative_variance=float(sum(evr)),
        n_clusters=n_clusters,
        cluster_k_selection=cluster_meta,
        notes=notes,
    )
