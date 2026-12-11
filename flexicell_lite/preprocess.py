"""Simple preprocessing: filtering, normalisation and imputation."""
import numpy as np
import pandas as pd


def filter_proteins(X: pd.DataFrame, groups: pd.Series, min_pct: float = 50) -> pd.DataFrame:
    """Keep proteins quantified in at least `min_pct` % of cells in at least one group.

    Filtering per group (instead of across all cells) keeps markers that are
    expressed in only one cell type.
    """
    keep = pd.Series(False, index=X.index)
    for g in groups.dropna().unique():
        cells = groups.index[groups == g]
        keep |= X[cells].notna().mean(axis=1) * 100 >= min_pct
    return X.loc[keep]


def median_normalise(X: pd.DataFrame) -> pd.DataFrame:
    """log2-transform and align every cell's median to the overall median."""
    L = np.log2(X)
    med = L.median()
    return L - med + med.median()


def minprob_impute(L: pd.DataFrame, shift: float = 1.8, width: float = 0.3, seed: int = 0) -> pd.DataFrame:
    """Replace missing values with low random values (left-censored imputation).

    In SCP, missing values are mostly low-abundance proteins below detection,
    so they are drawn from a narrow distribution below each cell's observed values.
    """
    rng = np.random.default_rng(seed)
    out = L.copy()
    for cell in L.columns:
        obs = L[cell].dropna()
        missing = L[cell].isna()
        out.loc[missing, cell] = rng.normal(obs.mean() - shift * obs.std(), width * obs.std(), missing.sum())
    return out
