"""Two-group comparison with a presence/absence test."""
import numpy as np
import pandas as pd
from scipy import stats


def _bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    n = ok.sum()
    order = np.argsort(p[ok])
    ranked = p[ok][order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.minimum(ranked, 1)
    out[ok] = adj
    return out


def compare_two_groups(L: pd.DataFrame, detected: pd.DataFrame, cells_a, cells_b, min_valid: int = 3) -> pd.DataFrame:
    """Welch t-test on log2 abundance plus Fisher's exact test on detection.

    L         : log2 matrix (proteins x cells), may still contain NaN
    detected  : boolean matrix of the *original* detections (before imputation),
                so imputed values never count as detected
    """
    A, B = L[cells_a], L[cells_b]
    t, p = stats.ttest_ind(A, B, axis=1, equal_var=False, nan_policy="omit")
    p = np.asarray(p, float)
    enough = (A.notna().sum(axis=1) >= min_valid) & (B.notna().sum(axis=1) >= min_valid)
    p[~enough.values] = np.nan

    da, db = detected[cells_a].sum(axis=1), detected[cells_b].sum(axis=1)
    p_det = [stats.fisher_exact([[a, len(cells_a) - a], [b, len(cells_b) - b]])[1] for a, b in zip(da, db)]

    res = pd.DataFrame({
        "log2FC": A.mean(axis=1) - B.mean(axis=1),
        "p": p, "padj": _bh(p),
        "pct_detected_A": da / len(cells_a) * 100,
        "pct_detected_B": db / len(cells_b) * 100,
        "detection_padj": _bh(p_det),
    }, index=L.index)
    return res.sort_values("p")
