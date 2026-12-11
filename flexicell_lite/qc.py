"""Per-cell quality control.

All matrices are proteins (rows) x cells (columns) with linear intensities;
missing values are NaN.
"""
import numpy as np
import pandas as pd


def cell_qc(X: pd.DataFrame) -> pd.DataFrame:
    """Basic per-cell metrics: identified proteins, total intensity and % missing."""
    return pd.DataFrame({
        "n_proteins": X.notna().sum(),
        "log10_TIC": np.log10(X.sum(min_count=1)),
        "pct_missing": X.isna().mean() * 100,
    })


def median_cv_per_cell(peptides: pd.DataFrame, protein_of: pd.Series, min_peptides: int = 3) -> pd.Series:
    """Median coefficient of variation of peptides belonging to the same protein, per cell.

    Idea (SCoPE2 / scp): in a good cell, peptides of one protein agree with each other,
    so their CV is low. Failed cells and empty wells give noisy peptides and a high CV.
    """
    P = peptides / peptides.median()            # remove cell-to-cell loading differences
    P = P.div(P.mean(axis=1), axis=0)           # put peptides on a common relative scale
    grouped = P.groupby(protein_of.reindex(P.index).values)
    cv = grouped.std() / grouped.mean()
    cv = cv.where(grouped.count() >= min_peptides)
    return cv.median()


def mad_flags(values: pd.Series, n_mads: float = 3.0, low_only: bool = False) -> pd.Series:
    """Flag values outside median +/- n_mads x MAD (robust outlier rule)."""
    med = values.median()
    mad = 1.4826 * (values - med).abs().median()
    low = values < med - n_mads * mad
    return low if low_only else (low | (values > med + n_mads * mad))
