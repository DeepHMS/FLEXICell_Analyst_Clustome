"""
FLEXI-Cell Analyst analysis engine.

All matrices are stored features x samples. Raw matrices are linear intensities
with missing values as NaN; processed matrices are log2.
"""
from __future__ import annotations

import io
import re
import threading
import numpy as np
import pandas as pd
from scipy import stats, special

# ----------------------------------------------------------------------------
# Parsing & column detection
# ----------------------------------------------------------------------------
NA_VALUES = ["", "NA", "NaN", "nan", " ", "NULL", "null", "#N/A", "Filtered", "-"]

KNOWN_ANNOT = {
    "protein.group", "protein.ids", "protein.names", "genes", "first.protein.description",
    "n.sequences", "n.proteotypic.sequences", "protein", "protein id", "entry name", "gene",
    "description", "protein length", "organism", "protein existence", "indistinguishable proteins",
    "combined total peptides", "combined spectral count", "combined unique spectral count",
    "combined total spectral count", "stripped.sequence", "modified.sequence", "precursor.id",
    "precursor.charge", "proteotypic", "peptide", "sequence", "modified peptide", "peptide sequence",
    "charge", "mapped genes", "mapped proteins", "peptide length", "prev aa", "next aa", "start", "end",
    "majority protein ids", "protein ids", "gene names", "fasta headers", "accession", "gene symbol",
}

PROT_CANDS = ["Protein.Group", "Protein", "Protein ID", "Protein.Ids", "Protein IDs", "Majority protein IDs",
              "Accession", "Protein.Names", "Protein Accession"]
GENE_CANDS = ["Genes", "Gene", "Gene names", "Gene Names", "Gene.Names", "Gene Symbol", "Gene_Symbol", "Mapped Genes"]
PEP_CANDS = ["Stripped.Sequence", "Modified.Sequence", "Peptide", "Peptide Sequence", "Sequence",
             "Modified Peptide", "Precursor.Id"]
RUN_CANDS = ["Experiment_Name", "Run", "File.Name", "Raw.file", "Raw file", "Sample", "Experiment", "Filename", "File"]
LABEL_CANDS = ["Sample_ID", "SampleID", "Sample.ID", "Label", "Cell_ID", "CellID", "Sample_Name", "Name"]

FILE_EXT = re.compile(r"\.(raw|d|mzml|mzxml|wiff2?|dia|mgf|parquet|tdf|csv|tsv)$", re.I)


def read_table(content: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(content))
    head = content[:20000].decode("utf-8", errors="ignore").splitlines()
    first = head[0] if head else ""
    sep = "\t" if (name.endswith((".tsv", ".txt")) or first.count("\t") > first.count(",")) else ","
    return pd.read_csv(io.BytesIO(content), sep=sep, low_memory=False, na_values=NA_VALUES)


def _pick(cols, cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def detect_columns(df: pd.DataFrame) -> dict:
    numeric, annot = [], []
    for c in df.columns:
        if str(c).strip().lower() in KNOWN_ANNOT:
            annot.append(c)
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            numeric.append(c)
        else:
            conv = pd.to_numeric(s, errors="coerce")
            nn = s.notna().sum()
            if nn > 0 and conv.notna().sum() / nn > 0.95:
                numeric.append(c)
            else:
                annot.append(c)
    return {
        "annot_cols": [str(c) for c in annot],
        "numeric_cols": [str(c) for c in numeric],
        "protein_col": _pick(annot, PROT_CANDS) or (annot[0] if annot else None),
        "gene_col": _pick(annot, GENE_CANDS),
        "peptide_col": _pick(annot, PEP_CANDS),
    }


def detect_meta(meta: pd.DataFrame) -> dict:
    cols = [str(c) for c in meta.columns]
    run = _pick(cols, RUN_CANDS) or cols[0]
    label = _pick(cols, LABEL_CANDS) or run
    groups = []
    for c in cols:
        if c in (run, label):
            continue
        groups.append(c)
    return {"columns": cols, "run_col": run, "label_col": label, "group_cols": groups}


def norm_name(s: str, strip: str = "") -> str:
    s = str(s).strip().replace("\\", "/").split("/")[-1]
    if strip:
        s = s.replace(strip, "")
    for _ in range(2):
        s = FILE_EXT.sub("", s)
    return s.strip().strip("_").lower()


def match_samples(data_cols, meta_runs, strip=""):
    """Return {data_col: meta_run} using exact then normalised matching."""
    meta_runs = [str(m) for m in meta_runs]
    exact = set(meta_runs)
    norm_meta = {}
    for m in meta_runs:
        norm_meta.setdefault(norm_name(m, strip), m)
    out = {}
    for c in data_cols:
        if str(c) in exact:
            out[c] = str(c)
        else:
            n = norm_name(c, strip)
            if n in norm_meta:
                out[c] = norm_meta[n]
    # ensure one-to-one
    seen, final = set(), {}
    for k, v in out.items():
        if v not in seen:
            final[k] = v
            seen.add(v)
    return final


def to_matrix(df: pd.DataFrame, id_col: str, sample_map: dict) -> pd.DataFrame:
    cols = list(sample_map.keys())
    X = df[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    X.columns = [sample_map[c] for c in cols]
    X = X.where(X > 0)
    ids = df[id_col].astype(str).fillna("NA").values
    X.index = pd.Index(ids)
    return X


# ----------------------------------------------------------------------------
# Small numeric helpers
# ----------------------------------------------------------------------------
def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(ranked, 1)
    out[ok] = res
    return out


def mad_bounds(x, nmads=3.0):
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = 1.4826 * np.nanmedian(np.abs(x - med))
    return med - nmads * mad, med + nmads * mad


def temp_fill(L: pd.DataFrame) -> pd.DataFrame:
    """Row-median fill for algorithms that cannot take NaN (does not touch stored data)."""
    med = L.median(axis=1)
    F = L.T.fillna(med).T
    return F.fillna(np.nanmin(L.values) if np.isfinite(np.nanmin(L.values)) else 0)


# ----------------------------------------------------------------------------
# QC
# ----------------------------------------------------------------------------
def per_sample_qc(X: pd.DataFrame) -> pd.DataFrame:
    L = np.log2(X)
    return pd.DataFrame({
        "n_features": X.notna().sum(),
        "total_intensity": X.sum(min_count=1),
        "log10_TIC": np.log10(X.sum(min_count=1)),
        "median_log2": L.median(),
        "pct_missing": X.isna().mean() * 100,
    })


def median_cv_per_cell(P: pd.DataFrame, pep_prot: pd.Series, min_pep: int = 3) -> pd.Series:
    """SCoPE2 / scp-style median CV: column- then row-normalise peptides,
    compute CV of peptides mapping to the same protein within each cell, and
    take the median over proteins. High values flag failed cells."""
    P = P / P.median(axis=0)
    P = P.div(P.mean(axis=1), axis=0)
    prot = pep_prot.reindex(P.index).values
    g = P.groupby(prot)
    m, s, n = g.mean(), g.std(ddof=1), g.count()
    cv = (s / m).where(n >= min_pep)
    return cv.median(axis=0)


def completeness_curve(X: pd.DataFrame):
    frac = X.notna().mean(axis=1).values * 100
    xs = np.arange(0, 101, 1)
    ys = np.array([(frac >= x).sum() for x in xs])
    return xs, ys


def jaccard(X: pd.DataFrame) -> np.ndarray:
    B = X.notna().values.T.astype(np.float32)
    inter = B @ B.T
    n = B.sum(1)
    union = n[:, None] + n[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(union > 0, inter / union, 0)
    return J


# ----------------------------------------------------------------------------
# PCA / variance decomposition
# ----------------------------------------------------------------------------
def pca(L: pd.DataFrame, n=10):
    from sklearn.decomposition import PCA
    F = temp_fill(L).T.values
    F = F - F.mean(0)
    n = int(max(2, min(n, F.shape[0] - 1, F.shape[1])))
    p = PCA(n_components=n, random_state=0)
    sc = p.fit_transform(F)
    return sc, p.explained_variance_ratio_


def variance_by_factor(scores, evr, meta: pd.DataFrame, factors):
    """PVCA-like: variance-weighted R^2 of each metadata factor on the top PCs."""
    k = min(len(evr), max(2, int(np.searchsorted(np.cumsum(evr), 0.6) + 1)))
    out = {}
    w = evr[:k]
    for f in factors:
        if f not in meta.columns:
            continue
        y = meta[f]
        if pd.api.types.is_numeric_dtype(y) and y.nunique() > 10:
            r2 = []
            for i in range(k):
                ok = y.notna().values
                if ok.sum() < 3:
                    r2.append(0); continue
                r = np.corrcoef(scores[ok, i], y.values[ok].astype(float))[0, 1]
                r2.append(0 if np.isnan(r) else r * r)
        else:
            lab = y.astype(str).values
            if len(set(lab)) < 2 or len(set(lab)) > len(lab) / 2:
                continue
            r2 = []
            for i in range(k):
                v = scores[:, i]
                tot = ((v - v.mean()) ** 2).sum()
                bet = sum(((v[lab == g].mean() - v.mean()) ** 2) * (lab == g).sum() for g in set(lab))
                r2.append(bet / tot if tot > 0 else 0)
        out[f] = float(np.dot(r2, w) / w.sum() * 100)
    return out, k, float(w.sum() * 100)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a.astype(str), b.astype(str))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
CONTAM = re.compile(r"(?:^|;)(?:CON__|cRAP|contam|Cont_|REV__|rev_)", re.I)


def filter_features(X: pd.DataFrame, min_valid_pct: float, mode: str, groups: pd.Series | None,
                    drop_contam: bool):
    keep = pd.Series(True, index=X.index)
    if drop_contam:
        keep &= ~X.index.to_series().str.contains(CONTAM)
    if mode == "group" and groups is not None:
        ok = pd.Series(False, index=X.index)
        for g in groups.dropna().unique():
            cols = groups.index[groups == g]
            ok |= X[cols].notna().mean(axis=1) * 100 >= min_valid_pct
        keep &= ok
    else:
        keep &= X.notna().mean(axis=1) * 100 >= min_valid_pct
    keep &= X.notna().sum(axis=1) > 0
    return X.loc[keep]


def quantile_norm(L: pd.DataFrame) -> pd.DataFrame:
    grid = np.linspace(0, 1, 512)
    refs = []
    for c in L.columns:
        v = np.sort(L[c].dropna().values)
        if len(v) > 1:
            refs.append(np.interp(grid, np.linspace(0, 1, len(v)), v))
    ref = np.mean(refs, axis=0)
    out = L.copy()
    for c in L.columns:
        s = L[c]
        ok = s.notna()
        if ok.sum() < 2:
            continue
        r = s[ok].rank(method="average").values
        q = (r - 0.5) / ok.sum()
        out.loc[ok, c] = np.interp(q, grid, ref)
    return out


def normalize(X: pd.DataFrame, method: str, row_center: bool) -> pd.DataFrame:
    if method == "tic":
        tic = X.sum(axis=0, min_count=1)
        L = np.log2(X / tic * tic.median())
    else:
        L = np.log2(X)
        if method == "median":
            med = L.median(axis=0)
            L = L - med + med.median()
        elif method == "quantile":
            L = quantile_norm(L)
    if row_center:
        L = L.sub(L.mean(axis=1), axis=0)
    return L


def knn_elbow(L: pd.DataFrame, ks=(1, 3, 5, 7, 9, 11, 15)):
    from sklearn.impute import KNNImputer
    miss = L.isna().sum(axis=1)
    top = miss.nsmallest(min(300, L.shape[0])).index
    D = L.loc[top]
    D = D.T.fillna(D.median(axis=1)).T
    rng = np.random.default_rng(42)
    mask = rng.random(D.shape) < 0.10
    M = D.values.copy()
    M[mask] = np.nan
    truth = D.values[mask]
    ks = [k for k in ks if k < L.shape[1]]
    errs = []
    for k in ks:
        imp = KNNImputer(n_neighbors=k).fit_transform(M.T).T
        errs.append(float(np.sqrt(np.mean((imp[mask] - truth) ** 2))))
    best = ks[int(np.argmin(errs))]
    return ks, errs, best


def impute(L: pd.DataFrame, method: str, k=5, shift=1.8, width=0.3, seed=0) -> pd.DataFrame:
    if method == "none" or not L.isna().values.any():
        return L
    if method == "knn":
        from sklearn.impute import KNNImputer
        arr = KNNImputer(n_neighbors=int(k)).fit_transform(L.T.values).T
        out = pd.DataFrame(arr, index=L.index, columns=L.columns)
        return out
    if method == "minprob":
        rng = np.random.default_rng(seed)
        out = L.copy()
        for c in L.columns:
            s = L[c]
            mu, sd = s.mean(), s.std()
            na = s.isna()
            out.loc[na, c] = rng.normal(mu - shift * sd, sd * width, na.sum())
        return out
    if method == "halfmin":
        mins = L.min(axis=1) - 1.0  # half of minimum on log2 scale
        return L.T.fillna(mins).T
    if method == "median":
        return L.T.fillna(L.median(axis=1)).T
    return L


def remove_batch(L: pd.DataFrame, batch: pd.Series, protect: pd.Series | None, method: str):
    batch = batch.reindex(L.columns).astype(str)
    if method == "center":
        out = L.copy()
        grand = L.mean(axis=1)
        for b in batch.unique():
            cols = batch.index[batch == b]
            out[cols] = L[cols].sub(L[cols].mean(axis=1), axis=0).add(grand, axis=0)
        return out
    # limma::removeBatchEffect-style: fit batch (sum-to-zero) + protected covariate, remove batch term
    levels = sorted(batch.unique())
    nb = len(levels)
    if nb < 2:
        return L
    B = np.zeros((len(batch), nb - 1))
    for j, lv in enumerate(levels[:-1]):
        B[:, j] = (batch.values == lv).astype(float)
    B[batch.values == levels[-1], :] = -1.0
    parts = [np.ones((len(batch), 1)), B]
    if protect is not None:
        pr = protect.reindex(L.columns).astype(str)
        pl = sorted(pr.unique())
        if len(pl) > 1:
            parts.append(np.column_stack([(pr.values == p).astype(float) for p in pl[1:]]))
    D = np.hstack(parts)
    Y = L.values
    out = Y.copy()
    if not np.isnan(Y).any():
        beta, *_ = np.linalg.lstsq(D, Y.T, rcond=None)
        out = Y - (B @ beta[1:1 + nb - 1]).T
    else:
        for i in range(Y.shape[0]):
            ok = ~np.isnan(Y[i])
            if ok.sum() <= D.shape[1]:
                continue
            Dk = D[ok]
            if np.linalg.matrix_rank(Dk) < D.shape[1]:
                continue
            beta, *_ = np.linalg.lstsq(Dk, Y[i, ok], rcond=None)
            out[i, ok] = Y[i, ok] - B[ok] @ beta[1:1 + nb - 1]
    return pd.DataFrame(out, index=L.index, columns=L.columns)


# ----------------------------------------------------------------------------
# Embedding & clustering
# ----------------------------------------------------------------------------
UMAP_LOCK = threading.Lock()


def embed(pcs: np.ndarray, method: str, n_neighbors=15, min_dist=0.3, perplexity=30, seed=42):
    if method == "pca":
        return pcs[:, :2]
    if method == "tsne":
        from sklearn.manifold import TSNE
        perp = float(min(perplexity, max(2, (pcs.shape[0] - 1) / 3)))
        return TSNE(n_components=2, perplexity=perp, random_state=seed, init="pca").fit_transform(pcs)
    import umap
    nn = int(min(n_neighbors, pcs.shape[0] - 1))
    with UMAP_LOCK:            # numba is not safe to run from two threads at once
        return umap.UMAP(n_neighbors=nn, min_dist=min_dist, random_state=seed).fit_transform(pcs)


def cluster(pcs: np.ndarray, method: str, k=4, resolution=1.0, n_neighbors=15, min_size=5, seed=0):
    n = pcs.shape[0]
    if method == "kmeans":
        from sklearn.cluster import KMeans
        lab = KMeans(n_clusters=int(k), n_init=10, random_state=seed).fit_predict(pcs)
    elif method == "hierarchical":
        from sklearn.cluster import AgglomerativeClustering
        lab = AgglomerativeClustering(n_clusters=int(k), linkage="ward").fit_predict(pcs)
    elif method == "hdbscan":
        from sklearn.cluster import HDBSCAN
        lab = HDBSCAN(min_cluster_size=int(min_size)).fit_predict(pcs)
    else:  # louvain on kNN graph (shared-neighbour weights)
        import networkx as nx
        from sklearn.neighbors import NearestNeighbors
        kk = int(min(n_neighbors, n - 1))
        nbrs = NearestNeighbors(n_neighbors=kk + 1).fit(pcs)
        _, idx = nbrs.kneighbors(pcs)
        sets = [set(r) for r in idx]
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for i in range(n):
            for j in idx[i, 1:]:
                w = len(sets[i] & sets[j]) / (2 * (kk + 1) - len(sets[i] & sets[j]))
                if w > 0:
                    G.add_edge(i, int(j), weight=w)
        comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
        lab = np.empty(n, int)
        for ci, c in enumerate(comms):
            for node in c:
                lab[node] = ci
    lab = np.asarray(lab)
    # relabel by size
    uniq, counts = np.unique(lab[lab >= 0], return_counts=True)
    order = uniq[np.argsort(-counts)]
    mp = {old: f"C{i + 1}" for i, old in enumerate(order)}
    return np.array([mp.get(l, "Noise") for l in lab], dtype=object)


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def _trigamma_inv(x):
    x = np.asarray(x, float)
    y = 0.5 + 1 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if np.all(-dif / y < 1e-8):
            break
    return y


def _fit_fdist(s2, df):
    ok = (s2 > 0) & np.isfinite(s2) & (df > 0)
    if ok.sum() < 10:
        return 0.0, 0.0
    z = np.log(s2[ok])
    d = df[ok]
    e = z - special.digamma(d / 2) + np.log(d / 2)
    emean = e.mean()
    evar = ((e - emean) ** 2).sum() / (len(e) - 1) - special.polygamma(1, d / 2).mean()
    if evar > 0:
        d0 = 2 * _trigamma_inv(evar)
        s02 = np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2))
    else:
        d0, s02 = np.inf, np.exp(emean)
    return float(d0), float(s02)


def two_group_test(A: np.ndarray, B: np.ndarray, method="moderated", min_valid=3):
    """Row-wise tests between column-sets A and B (NaN-aware). Returns dict of arrays."""
    na, nb = (~np.isnan(A)).sum(1), (~np.isnan(B)).sum(1)
    with np.errstate(all="ignore"):
        ma, mb = np.nanmean(A, 1), np.nanmean(B, 1)
        va, vb = np.nanvar(A, 1, ddof=1), np.nanvar(B, 1, ddof=1)
    fc = ma - mb
    valid = (na >= min_valid) & (nb >= min_valid)
    p = np.full(len(fc), np.nan)
    tstat = np.full(len(fc), np.nan)
    se = np.full(len(fc), np.nan)
    with np.errstate(all="ignore"):
        if method == "welch":
            se = np.sqrt(va / na + vb / nb)
            tstat = fc / se
            dfw = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
            p = 2 * stats.t.sf(np.abs(tstat), dfw)
        elif method == "mwu":
            Af = np.where(np.isnan(A), -np.inf, A)
            Bf = np.where(np.isnan(B), -np.inf, B)
            r = stats.mannwhitneyu(Af, Bf, axis=1, alternative="two-sided")
            p = r.pvalue
            tstat = r.statistic / (A.shape[1] * B.shape[1]) - 0.5
            se = np.sqrt(va / na + vb / nb)
        else:  # moderated t (limma eBayes)
            df = (na + nb - 2).astype(float)
            s2 = ((na - 1) * va + (nb - 1) * vb) / df
            ok = valid & np.isfinite(s2)
            d0, s02 = _fit_fdist(s2[ok], df[ok])
            if np.isinf(d0):
                s2p = np.full_like(s2, s02)
                dft = np.full_like(df, 1e6)
            else:
                s2p = (d0 * s02 + df * s2) / (d0 + df)
                dft = df + d0
            se = np.sqrt(s2p * (1 / na + 1 / nb))
            tstat = fc / se
            p = 2 * stats.t.sf(np.abs(tstat), dft)
    p = np.where(valid, np.maximum(p, 1e-300), np.nan)
    return {"log2FC": fc, "t": tstat, "se": se, "p": p, "padj": bh(p), "meanA": ma, "meanB": mb,
            "nA": na, "nB": nb}


def detection_test(DA: np.ndarray, DB: np.ndarray):
    """Fisher exact test on detection (presence/absence) – SCP on/off markers."""
    a = DA.sum(1); b = DA.shape[1] - a
    c = DB.sum(1); d = DB.shape[1] - c
    p = np.array([stats.fisher_exact([[a[i], b[i]], [c[i], d[i]]])[1] for i in range(len(a))])
    return a / DA.shape[1] * 100, c / DB.shape[1] * 100, p


def auroc_rows(A: np.ndarray, B: np.ndarray):
    Af = np.where(np.isnan(A), -1e9, A)
    Bf = np.where(np.isnan(B), -1e9, B)
    allv = np.hstack([Af, Bf])
    ranks = stats.rankdata(allv, axis=1)
    ra = ranks[:, :A.shape[1]].sum(1)
    U = ra - A.shape[1] * (A.shape[1] + 1) / 2
    return U / (A.shape[1] * B.shape[1])


# ============================================================================
# v2.1 additions: multiple-testing options, effect sizes, extra tests,
# ComBat, multi-factor batch removal, mixing metrics, pseudotime, Harmony
# ============================================================================
def padjust(p, method="BH"):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0 or method == "none":
        return p.copy()
    if method == "BH":
        return bh(p)
    if method == "BY":
        c = np.sum(1.0 / np.arange(1, n + 1))
        r = bh(p) * c
        return np.minimum(r, 1)
    if method == "bonferroni":
        out[ok] = np.minimum(pv * n, 1)
        return out
    if method == "holm":
        order = np.argsort(pv)
        adj = np.maximum.accumulate((n - np.arange(n)) * pv[order])
        res = np.empty(n); res[order] = np.minimum(adj, 1)
        out[ok] = res
        return out
    if method == "qvalue":  # Storey (lambda = 0.5)
        pi0 = min(1.0, np.mean(pv > 0.5) / 0.5) if n > 10 else 1.0
        return np.minimum(bh(p) * max(pi0, 0.05), 1)
    return bh(p)


def effect_sizes(A, B):
    with np.errstate(all="ignore"):
        na, nb = (~np.isnan(A)).sum(1), (~np.isnan(B)).sum(1)
        va, vb = np.nanvar(A, 1, ddof=1), np.nanvar(B, 1, ddof=1)
        sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
        d = (np.nanmean(A, 1) - np.nanmean(B, 1)) / sp
        g = d * (1 - 3 / (4 * (na + nb) - 9))
    return d, g


def _moderate(s2, df):
    ok = np.isfinite(s2) & (df > 0)
    d0, s02 = _fit_fdist(s2[ok], df[ok]) if ok.sum() >= 10 else (0.0, 0.0)
    if d0 == 0:
        return s2, df
    if np.isinf(d0):
        return np.full_like(s2, s02), np.full_like(df, 1e6)
    return (d0 * s02 + df * s2) / (d0 + df), df + d0


def design_matrix(meta: pd.DataFrame, cols, numeric_cols=()):
    """Covariate block: one-hot (drop first) for categorical, centred values for numeric."""
    parts, names = [], []
    for c in cols:
        if c not in meta:
            continue
        if c in numeric_cols or (pd.api.types.is_numeric_dtype(meta[c]) and meta[c].nunique() > 12):
            v = pd.to_numeric(meta[c], errors="coerce").astype(float)
            v = v.fillna(v.mean())
            parts.append((v - v.mean()).values[:, None]); names.append(c)
        else:
            lv = sorted(meta[c].astype(str).unique())
            for l in lv[1:]:
                parts.append((meta[c].astype(str).values == l).astype(float)[:, None]); names.append(f"{c}={l}")
    if not parts:
        return np.zeros((len(meta), 0)), []
    return np.hstack(parts), names


def lm_test(Y: np.ndarray, grp: np.ndarray, cov: np.ndarray, moderated=True):
    """Per-feature OLS  y ~ 1 + group + covariates ; test the group coefficient (limma-style)."""
    n = Y.shape[1]
    X = np.column_stack([np.ones(n), grp.astype(float), cov]) if cov.size else np.column_stack([np.ones(n), grp.astype(float)])
    p_ = X.shape[1]
    nf = Y.shape[0]
    beta = np.full(nf, np.nan); se = np.full(nf, np.nan); s2 = np.full(nf, np.nan); dfr = np.zeros(nf)
    full = ~np.isnan(Y).any(1)
    if full.any() and np.linalg.matrix_rank(X) == p_:
        XtXi = np.linalg.inv(X.T @ X)
        B = XtXi @ X.T @ Y[full].T
        R = Y[full].T - X @ B
        s2[full] = (R ** 2).sum(0) / (n - p_)
        beta[full] = B[1]
        se[full] = np.sqrt(XtXi[1, 1])
        dfr[full] = n - p_
    for i in np.where(~full)[0]:
        ok = ~np.isnan(Y[i])
        Xi = X[ok]
        if ok.sum() <= p_ + 1 or np.linalg.matrix_rank(Xi) < p_ or len(set(grp[ok])) < 2:
            continue
        XtXi = np.linalg.inv(Xi.T @ Xi)
        b = XtXi @ Xi.T @ Y[i, ok]
        r = Y[i, ok] - Xi @ b
        dfr[i] = ok.sum() - p_
        s2[i] = (r ** 2).sum() / dfr[i]
        beta[i] = b[1]; se[i] = np.sqrt(XtXi[1, 1])
    if moderated:
        s2m, dft = _moderate(s2, dfr)
    else:
        s2m, dft = s2, dfr
    with np.errstate(all="ignore"):
        sec = se * np.sqrt(s2m)
        t = beta / sec
        p = 2 * stats.t.sf(np.abs(t), dft)
    p = np.where(dfr > 0, np.maximum(p, 1e-300), np.nan)
    return beta, sec, t, p


def hurdle_test(LA, LB, DA, DB):
    """Two-part test (Lachenbruch): detection (two-proportion z) + abundance of detected
    values (Welch t); combined chi-square with 2 df. Suited to SCP missingness."""
    xa, xb = DA.sum(1), DB.sum(1)
    na, nb = DA.shape[1], DB.shape[1]
    pa, pb = xa / na, xb / nb
    pp = (xa + xb) / (na + nb)
    with np.errstate(all="ignore"):
        zb = (pa - pb) / np.sqrt(pp * (1 - pp) * (1 / na + 1 / nb))
    zb = np.nan_to_num(zb, nan=0.0, posinf=0.0, neginf=0.0)
    OA, OB = np.where(DA, LA, np.nan), np.where(DB, LB, np.nan)
    r = two_group_test(OA, OB, "welch", min_valid=2)
    zc = np.where(np.isnan(r["p"]), 0.0, stats.norm.isf(np.clip(r["p"], 1e-300, 1) / 2) * np.sign(np.nan_to_num(r["log2FC"])))
    dfc = 1 + (~np.isnan(r["p"])).astype(int)
    X2 = zb ** 2 + zc ** 2
    p = stats.chi2.sf(X2, dfc)
    return np.maximum(p, 1e-300), zb, zc, r["log2FC"]


def permutation_test(A, B, n_perm=1000, seed=0):
    rng = np.random.default_rng(seed)
    M = np.hstack([A, B])
    na = A.shape[1]

    def tstat(X, idx_a):
        a, b = X[:, idx_a], np.delete(X, idx_a, axis=1)
        with np.errstate(all="ignore"):
            return (np.nanmean(a, 1) - np.nanmean(b, 1)) / np.sqrt(
                np.nanvar(a, 1, ddof=1) / (~np.isnan(a)).sum(1) + np.nanvar(b, 1, ddof=1) / (~np.isnan(b)).sum(1))

    t0 = np.abs(tstat(M, np.arange(na)))
    cnt = np.zeros(M.shape[0])
    for _ in range(int(n_perm)):
        idx = rng.permutation(M.shape[1])[:na]
        cnt += np.abs(tstat(M, idx)) >= t0
    p = (cnt + 1) / (n_perm + 1)
    return np.where(np.isnan(t0), np.nan, p)


def paired_test(LA: pd.DataFrame, LB: pd.DataFrame, pairA: pd.Series, pairB: pd.Series, moderated=True, min_pairs=3):
    """Paired t-test on pseudobulk means per pairing unit (e.g. donor)."""
    units = sorted(set(pairA.astype(str)) & set(pairB.astype(str)))
    if len(units) < min_pairs:
        raise ValueError(f"Only {len(units)} pairing units contain both groups (need ≥{min_pairs}).")
    MA = np.column_stack([LA.loc[:, (pairA.astype(str) == u).values].mean(axis=1).values for u in units])
    MB = np.column_stack([LB.loc[:, (pairB.astype(str) == u).values].mean(axis=1).values for u in units])
    Dd = MA - MB
    n = (~np.isnan(Dd)).sum(1).astype(float)
    with np.errstate(all="ignore"):
        m = np.nanmean(Dd, 1)
        s2 = np.nanvar(Dd, 1, ddof=1)
    df = n - 1
    if moderated:
        s2, dft = _moderate(s2, df)
    else:
        dft = df
    with np.errstate(all="ignore"):
        se = np.sqrt(s2 / n)
        t = m / se
        p = 2 * stats.t.sf(np.abs(t), dft)
    p = np.where(n >= min_pairs, np.maximum(p, 1e-300), np.nan)
    return m, se, t, p, len(units)


def pseudobulk(L: pd.DataFrame, by: pd.Series, grp: pd.Series):
    """Average cells per (aggregation unit × group) to avoid pseudoreplication."""
    key = by.astype(str) + "||" + grp.astype(str)
    agg = L.T.groupby(key.values).mean().T
    g = pd.Series([k.split("||")[1] for k in agg.columns], index=agg.columns)
    u = pd.Series([k.split("||")[0] for k in agg.columns], index=agg.columns)
    return agg, g, u


def multigroup_test(L: np.ndarray, labels: np.ndarray, method="anova", min_valid=2):
    groups = [g for g in pd.unique(labels)]
    nf = L.shape[0]
    stat = np.full(nf, np.nan); p = np.full(nf, np.nan); eff = np.full(nf, np.nan)
    if method == "anova":
        with np.errstate(all="ignore"):
            gm = np.nanmean(L, 1)
            ssb = np.zeros(nf); ssw = np.zeros(nf); k = np.zeros(nf); N = np.zeros(nf)
            for g in groups:
                X = L[:, labels == g]
                n = (~np.isnan(X)).sum(1)
                m = np.nanmean(X, 1)
                okg = n >= min_valid
                ssb += np.where(okg, n * (m - gm) ** 2, 0)
                ssw += np.where(okg, np.nansum((X - m[:, None]) ** 2, 1), 0)
                k += okg; N += np.where(okg, n, 0)
            F = (ssb / (k - 1)) / (ssw / (N - k))
            p = stats.f.sf(F, k - 1, N - k)
            stat = F
            eff = ssb / (ssb + ssw)
        valid = k >= 2
    else:  # Kruskal–Wallis
        valid = np.zeros(nf, bool)
        for i in range(nf):
            arrs = [L[i, labels == g] for g in groups]
            arrs = [a[~np.isnan(a)] for a in arrs]
            arrs = [a for a in arrs if len(a) >= min_valid]
            if len(arrs) < 2:
                continue
            try:
                h, pv = stats.kruskal(*arrs)
            except ValueError:
                continue
            Ntot = sum(len(a) for a in arrs)
            stat[i], p[i], eff[i] = h, pv, (h - len(arrs) + 1) / (Ntot - len(arrs)) if Ntot > len(arrs) else np.nan
            valid[i] = True
    p = np.where(valid, np.maximum(p, 1e-300), np.nan)
    return stat, p, eff


# ---------------------------------------------------------------- imputation
def impute_hybrid(L: pd.DataFrame, k=5, thr=50, shift=1.8, width=0.3):
    """MinProb for mostly-missing proteins (likely MNAR), kNN for the rest (likely MAR)."""
    miss = L.isna().mean(axis=1) * 100
    hi = miss > thr
    out = L.copy()
    if (~hi).sum() > 1:
        out.loc[~hi] = impute(L.loc[~hi], "knn", k=k)
    if hi.any():
        mp = impute(L, "minprob", shift=shift, width=width)
        out.loc[hi] = mp.loc[hi]
    return out


# ---------------------------------------------------------------- batch
def combat(L: pd.DataFrame, batch: pd.Series, protect: pd.DataFrame | None = None, mean_only=False):
    """Parametric empirical-Bayes ComBat (Johnson et al. 2007). Requires no missing values."""
    Y = L.values.astype(float)
    if np.isnan(Y).any():
        raise ValueError("ComBat needs a complete matrix – choose an imputation method first.")
    b = batch.reindex(L.columns).astype(str).values
    levels = sorted(set(b))
    nb = len(levels)
    if nb < 2:
        return L
    n = Y.shape[1]
    Xb = np.column_stack([(b == l).astype(float) for l in levels])
    nbatch = Xb.sum(0)
    if (nbatch < 2).any():
        raise ValueError("Every batch needs at least 2 samples for ComBat.")
    mod = protect if protect is not None and protect.size else np.zeros((n, 0))
    design = np.hstack([Xb, mod])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Batch is confounded with the protected variable – ComBat cannot separate them.")
    Bh = np.linalg.solve(design.T @ design, design.T @ Y.T)
    grand = (nbatch / n) @ Bh[:nb]
    var_pooled = ((Y - (design @ Bh).T) ** 2).mean(1)
    var_pooled[var_pooled <= 0] = np.median(var_pooled[var_pooled > 0]) if (var_pooled > 0).any() else 1
    stand = grand[:, None] + ((np.hstack([np.zeros_like(Xb), mod]) @ Bh).T if mod.size else 0)
    S = (Y - stand) / np.sqrt(var_pooled)[:, None]
    gamma_hat = np.linalg.solve(Xb.T @ Xb, Xb.T @ S.T)  # nb x genes
    delta_hat = np.vstack([S[:, b == l].var(1, ddof=1) for l in levels])
    delta_hat[delta_hat <= 0] = 1e-6
    gamma_bar = gamma_hat.mean(1)
    t2 = gamma_hat.var(1, ddof=1)
    m = delta_hat.mean(1); s2 = delta_hat.var(1, ddof=1)
    a_pr = (2 * s2 + m ** 2) / s2
    b_pr = (m * s2 + m ** 3) / s2
    g_star, d_star = np.zeros_like(gamma_hat), np.ones_like(delta_hat)
    for i, l in enumerate(levels):
        Si = S[:, b == l]
        ni = Si.shape[1]
        g_old, d_old = gamma_hat[i].copy(), delta_hat[i].copy()
        for _ in range(200):
            g_new = (t2[i] * ni * gamma_hat[i] + d_old * gamma_bar[i]) / (t2[i] * ni + d_old)
            if mean_only:
                d_new = np.ones_like(d_old)
            else:
                ss = ((Si - g_new[:, None]) ** 2).sum(1)
                d_new = (0.5 * ss + b_pr[i]) / (ni / 2 + a_pr[i] - 1)
            conv = max(np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-12)),
                       np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-12)))
            g_old, d_old = g_new, d_new
            if conv < 1e-4:
                break
        g_star[i], d_star[i] = g_old, d_old
    out = S.copy()
    for i, l in enumerate(levels):
        idx = b == l
        out[:, idx] = (S[:, idx] - g_star[i][:, None]) / np.sqrt(d_star[i])[:, None]
    out = out * np.sqrt(var_pooled)[:, None] + stand
    return pd.DataFrame(out, index=L.index, columns=L.columns)


def remove_batch_multi(L: pd.DataFrame, meta: pd.DataFrame, batch_cols, covar_cols, protect_cols, numeric_cols):
    """limma::removeBatchEffect generalised: several batch factors and numeric covariates."""
    m = meta.loc[L.columns]
    parts = []
    for c in batch_cols:
        lv = sorted(m[c].astype(str).unique())
        if len(lv) < 2:
            continue
        Bc = np.zeros((len(m), len(lv) - 1))
        for j, l in enumerate(lv[:-1]):
            Bc[:, j] = (m[c].astype(str).values == l)
        Bc[m[c].astype(str).values == lv[-1], :] = -1
        parts.append(Bc)
    for c in covar_cols:
        v = pd.to_numeric(m[c], errors="coerce").astype(float)
        v = v.fillna(v.mean())
        parts.append((v - v.mean()).values[:, None])
    if not parts:
        return L
    B = np.hstack(parts)
    P, _ = design_matrix(m, protect_cols, numeric_cols)
    D = np.hstack([np.ones((len(m), 1)), B, P])
    nb = B.shape[1]
    Y = L.values
    out = Y.copy()
    if np.linalg.matrix_rank(D) < D.shape[1]:
        raise ValueError("Batch factors are confounded with the protected variable(s); correction would remove biology.")
    if not np.isnan(Y).any():
        beta, *_ = np.linalg.lstsq(D, Y.T, rcond=None)
        out = Y - (B @ beta[1:1 + nb]).T
    else:
        for i in range(Y.shape[0]):
            ok = ~np.isnan(Y[i])
            if ok.sum() <= D.shape[1] or np.linalg.matrix_rank(D[ok]) < D.shape[1]:
                continue
            beta, *_ = np.linalg.lstsq(D[ok], Y[i, ok], rcond=None)
            out[i, ok] = Y[i, ok] - B[ok] @ beta[1:1 + nb]
    return pd.DataFrame(out, index=L.index, columns=L.columns)


def confounding_report(meta: pd.DataFrame, batch_cols, protect_cols):
    """Return (blocking errors, warnings) for batch vs biology confounding."""
    errs, warns = [], []
    for bcol in batch_cols:
        for pcol in protect_cols:
            if bcol == pcol or bcol not in meta or pcol not in meta:
                continue
            v = cramers_v(meta[bcol], meta[pcol])
            ct = pd.crosstab(meta[bcol].astype(str), meta[pcol].astype(str))
            single = (ct.gt(0).sum(axis=1) == 1).sum()
            if np.isfinite(v) and v > 0.999:
                errs.append(f"'{bcol}' is fully confounded with '{pcol}' (Cramér's V = 1). Correcting would erase the biological difference.")
            elif np.isfinite(v) and v > 0.6:
                warns.append(f"'{bcol}' is strongly associated with '{pcol}' (Cramér's V = {v:.2f}); interpret corrected results with care.")
            if single and not (np.isfinite(v) and v > 0.999):
                warns.append(f"{single} level(s) of '{bcol}' contain only one '{pcol}' group.")
    return errs, warns


def mixing_metrics(pcs: np.ndarray, labels: np.ndarray, k=30):
    """LISI-style neighbourhood diversity (normalised 0–1) and silhouette width for a label."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import silhouette_score
    lab = np.asarray(labels).astype(str)
    uniq = np.unique(lab)
    if len(uniq) < 2 or len(lab) < 5:
        return {"lisi": np.nan, "asw": np.nan}
    kk = int(min(k, len(lab) - 1))
    idx = NearestNeighbors(n_neighbors=kk + 1).fit(pcs).kneighbors(pcs, return_distance=False)[:, 1:]
    codes = np.searchsorted(uniq, lab)
    simpson = np.zeros(len(lab))
    for c in range(len(uniq)):
        simpson += ((codes[idx] == c).mean(1)) ** 2
    lisi = 1 / simpson
    try:
        asw = float(silhouette_score(pcs, lab))
    except Exception:
        asw = np.nan
    return {"lisi": float((lisi.mean() - 1) / (len(uniq) - 1)), "asw": asw}


def harmony(pcs: np.ndarray, meta: pd.DataFrame, cols):
    import harmonypy
    ho = harmonypy.run_harmony(pcs, meta.reset_index(drop=True)[cols].astype(str), cols, max_iter_harmony=20, verbose=False)
    return np.asarray(ho.Z_corr).T


# ---------------------------------------------------------------- pseudotime
def diffusion_pseudotime(pcs: np.ndarray, root_mask: np.ndarray, n_comp=10, k=15):
    from sklearn.neighbors import NearestNeighbors
    n = pcs.shape[0]
    kk = int(min(k, n - 1))
    dist, idx = NearestNeighbors(n_neighbors=kk + 1).fit(pcs).kneighbors(pcs)
    sigma = dist[:, -1] + 1e-12
    W = np.zeros((n, n))
    for i in range(n):
        W[i, idx[i]] = np.exp(-dist[i] ** 2 / (sigma[i] * sigma[idx[i]]))
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0)
    d = W.sum(1)
    Ms = W / np.sqrt(np.outer(d, d))
    vals, vecs = np.linalg.eigh(Ms)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    psi = vecs / vecs[:, [0]]
    nc = int(min(n_comp, n - 2))
    lam = vals[1:nc + 1]
    dc = psi[:, 1:nc + 1] * (lam / (1 - lam + 1e-9))
    rm = np.where(root_mask)[0]
    if len(rm) == 0:
        rm = np.arange(n)
    root = rm[np.argmin(dc[rm, 0])] if np.mean(dc[rm, 0]) < np.mean(dc[:, 0]) else rm[np.argmax(dc[rm, 0])]
    pt = np.sqrt(((dc - dc[root]) ** 2).sum(1))
    pt = (pt - pt.min()) / (pt.max() - pt.min() + 1e-12)
    return pt, psi[:, 1:3], int(root)
