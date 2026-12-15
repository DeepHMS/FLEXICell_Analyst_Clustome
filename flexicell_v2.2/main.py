"""FLEXI-Cell Analyst – FastAPI server (Hugging Face Docker Space, port 7860)."""
from __future__ import annotations

import functools
import io
import json
import re
import math
import shutil
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from fastapi import Body, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from plotly.subplots import make_subplots
from scipy import stats

from . import figures as F
from . import pipeline as P
from .demo import make_demo

APP_VERSION = "2.2.0"
STATIC = Path(__file__).parent / "static"
app = FastAPI(title="FLEXI-Cell Analyst", version=APP_VERSION)
from fastapi.middleware.gzip import GZipMiddleware
app.add_middleware(GZipMiddleware, minimum_size=2000)


# ----------------------------------------------------------------------------
# Session store
# ----------------------------------------------------------------------------
class Session:
    def __init__(self):
        self.touched = time.time()
        self.lock = threading.Lock()
        self.pending = {}
        self.cm_files = {}
        self.cm_genelist = None
        self.reset()

    def reset(self):
        self.prot_raw = None      # features x samples (linear)
        self.prot_ann = None      # index feature -> Protein, Gene
        self.pep_raw = None
        self.pep_ann = None       # index peptide -> Peptide, Protein, Gene
        self.meta = None          # index sample key, has Label
        self.group_cols, self.num_cols = [], []
        self.colors = {}
        self.active = []
        self.history = []
        self.removed = {}         # sample -> reason
        self.qc = None
        self.flags = {}
        self.proc = None          # log2 processed protein matrix
        self.proc_detect = None   # detection mask (pre-imputation)
        self.proc_pep = None
        self.proc_pep_detect = None
        self.pcs = None
        self.pcs_evr = None
        self.emb = {}
        self.de = None
        self.de_pep = None
        self.de_info = {}
        self.markers = None
        self.biomarker = None
        self.methods = {}
        self.params = {}
        self.multi = None
        self.pcs_raw = None
        self.pcs_harmony = []
        self.user_colors = set()
        self.palette = "okabe"
        self.cm = {}
        self.cm_colors = {}

    def m(self):
        return self.meta.loc[self.active]


SESSIONS: dict[str, Session] = {}
SLOCK = threading.Lock()


def delete_cm_files(sid: str):
    """Delete the Clustome files a session uploaded to disk."""
    name = "".join(ch for ch in sid if ch.isalnum())[:40]
    if name:
        shutil.rmtree(CM_DIR / name, ignore_errors=True)


def purge_expired():
    """Drop sessions idle for 6 hours, together with their uploaded Clustome files."""
    now = time.time()
    with SLOCK:
        old = [k for k, s in SESSIONS.items() if now - s.touched > 6 * 3600]
        for k in old:
            SESSIONS.pop(k, None)
            delete_cm_files(k)


def get_session(sid: str | None) -> Session:
    if not sid:
        raise HTTPException(400, "Missing session id")
    purge_expired()
    with SLOCK:
        now = time.time()
        s = SESSIONS.get(sid)
        if s is None:
            s = SESSIONS[sid] = Session()
        s.touched = now
        return s


def one_at_a_time(fn):
    """Analyses run in worker threads so one user's job never blocks the others.
    Steps of the same session still run one after another."""
    @functools.wraps(fn)
    def run(*args, x_session=None, **kw):
        s = get_session(x_session)
        with s.lock:
            return fn(*args, x_session=x_session, **kw)
    return run


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o


def ok(payload: dict):
    return JSONResponse(clean(payload))


def records(df: pd.DataFrame, n=None):
    d = df if n is None else df.head(n)
    return json.loads(d.to_json(orient="records", double_precision=6))


@app.exception_handler(Exception)
async def all_errors(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
    import traceback
    traceback.print_exc()
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


def need(s: Session, what="data"):
    if s.meta is None:
        raise HTTPException(400, "Upload and map your data first (tab 1).")
    if what == "proc" and s.proc is None:
        raise HTTPException(400, "Run preprocessing first (tab 5).")


def flabel(s: Session, ids, level="protein"):
    ann = s.prot_ann if level == "protein" else s.pep_ann
    out = []
    for i in ids:
        if level == "protein":
            g = ann.at[i, "Gene"] if i in ann.index else None
            out.append(str(g) if g is not None and str(g) not in ("nan", "", "None") else str(i))
        else:
            g = ann.at[i, "Gene"] if i in ann.index else ""
            out.append(f"{i} ({g})" if g and str(g) != "nan" else str(i))
    return out


def resolve(s: Session, names, level="protein"):
    """Accept feature IDs or gene names (case-insensitive)."""
    M = s.proc if level == "protein" else s.proc_pep
    ann = s.prot_ann if level == "protein" else s.pep_ann
    if M is None:
        return []
    out = []
    gene = ann.loc[ann.index.intersection(M.index), "Gene"].astype(str).str.upper()
    for n in names or []:
        n = str(n).strip()
        if not n:
            continue
        if n in M.index:
            out.append(n)
            continue
        hit = gene.index[gene == n.upper()]
        if len(hit) == 0:
            hit = gene.index[gene.str.split(";").apply(lambda g: n.upper() in g)]
        out.extend(list(hit[:1]) if level == "protein" else list(hit))
    return list(dict.fromkeys(out))


def colors_payload(s: Session):
    out = {}
    for c in s.group_cols + ["Cluster"]:
        if s.meta is not None and c in s.meta:
            vals = sorted(s.meta[c].dropna().astype(str).unique(), key=str)
            out[c] = F.colmap(s.colors, c, vals)
    s.colors.update(out)
    return out


# ----------------------------------------------------------------------------
# Upload & mapping
# ----------------------------------------------------------------------------
@app.post("/api/upload")
async def upload(data: UploadFile = File(None), meta: UploadFile = File(None), peptide: UploadFile = File(None),
                 x_session: str = Header(None)):
    s = get_session(x_session)
    info = {}
    for key, f in (("data", data), ("meta", meta), ("peptide", peptide)):
        if f is None or not f.filename:
            continue
        df = await run_in_threadpool(P.read_table, await f.read(), f.filename)
        s.pending[key] = df
        s.pending[key + "_name"] = f.filename
    return ok(pending_info(s))


@app.post("/api/demo")
def demo(x_session: str = Header(None)):
    s = get_session(x_session)
    prot, pep, meta = make_demo()
    s.pending = {"data": prot, "peptide": pep, "meta": meta, "data_name": "demo_protein_matrix.tsv",
                 "peptide_name": "demo_peptide_matrix.tsv", "meta_name": "demo_metadata.csv"}
    return ok(pending_info(s))


@app.get("/api/demo/download")
def demo_download():
    prot, pep, meta = make_demo()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("demo_protein_matrix.tsv", prot.to_csv(sep="\t", index=False))
        z.writestr("demo_peptide_matrix.tsv", pep.to_csv(sep="\t", index=False))
        z.writestr("demo_metadata.csv", meta.to_csv(index=False))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": "attachment; filename=FLEXICell_Analyst_demo.zip"})


def pending_info(s: Session):
    out = {}
    if "data" in s.pending:
        d = s.pending["data"]
        det = P.detect_columns(d)
        out["data"] = {"name": s.pending.get("data_name"), "shape": list(d.shape), **det,
                       "preview": records(d.head(5).astype(str))}
    if "peptide" in s.pending:
        d = s.pending["peptide"]
        det = P.detect_columns(d)
        out["peptide"] = {"name": s.pending.get("peptide_name"), "shape": list(d.shape), **det}
    if "meta" in s.pending:
        m = s.pending["meta"]
        out["meta"] = {"name": s.pending.get("meta_name"), "shape": list(m.shape), **P.detect_meta(m),
                       "preview": records(m.head(8).astype(str))}
    return out


@app.post("/api/map")
@one_at_a_time
def map_data(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    if "data" not in s.pending or "meta" not in s.pending:
        raise HTTPException(400, "Upload both a protein matrix and a metadata table.")
    d, m = s.pending["data"], s.pending["meta"].copy()
    det = P.detect_columns(d)
    pcol = b.get("protein_col") or det["protein_col"]
    gcol = b.get("gene_col") or det["gene_col"]
    flt = (b.get("sample_filter") or "").strip()
    run_col = b.get("run_col") or P.detect_meta(m)["run_col"]
    label_col = b.get("label_col") or P.detect_meta(m)["label_col"]
    cand = [c for c in det["numeric_cols"] if (flt in c if flt else True)]
    m[run_col] = m[run_col].astype(str)
    if m[run_col].duplicated().any():
        raise HTTPException(400, f"Metadata column '{run_col}' has duplicated values; it must be unique per run.")
    mp = P.match_samples(cand, m[run_col].tolist(), flt)
    unmatched_data = [c for c in cand if c not in mp]
    unmatched_meta = sorted(set(m[run_col]) - set(mp.values()))
    if len(mp) < 3:
        raise HTTPException(400, f"Only {len(mp)} sample columns matched metadata '{run_col}'. "
                                 "Check the run column / sample-column filter.")
    s.reset()
    X = P.to_matrix(d, pcol, mp)
    ann = pd.DataFrame({"Protein": d[pcol].astype(str).values,
                        "Gene": d[gcol].astype(str).values if gcol else d[pcol].astype(str).values}, index=X.index)
    if X.index.duplicated().any():
        X = X.groupby(level=0).sum(min_count=1)
        ann = ann[~ann.index.duplicated()].reindex(X.index)
    X = X.loc[X.notna().any(axis=1)]
    s.prot_raw, s.prot_ann = X, ann.reindex(X.index)

    meta = m.set_index(run_col).loc[list(X.columns)].copy()
    meta["Label"] = meta[label_col].astype(str) if label_col != run_col else meta.index.astype(str)
    if meta["Label"].duplicated().any():
        meta["Label"] = meta["Label"] + "_" + pd.Series(range(len(meta)), index=meta.index).astype(str)
    gcols = b.get("group_cols") or [c for c in meta.columns if c not in ("Label", label_col)
                                         and meta[c].nunique() < len(meta)]
    s.group_cols, s.num_cols = [], []
    for c in gcols:
        if c not in meta:
            continue
        num = pd.to_numeric(meta[c], errors="coerce")
        if num.notna().mean() > 0.8 and meta[c].nunique() > 12:
            meta[c] = num
            s.num_cols.append(c)
        else:
            meta[c] = meta[c].astype("string").astype(object).where(meta[c].notna(), np.nan)
            s.group_cols.append(c)
    s.meta = meta
    s.active = list(X.columns)
    s.params["mapping"] = {"protein_col": pcol, "gene_col": gcol, "sample_filter": flt, "run_col": run_col,
                           "label_col": label_col, "files": {k: s.pending.get(k + "_name") for k in ("data", "meta", "peptide")}}

    pep_report = None
    if "peptide" in s.pending:
        pd_ = s.pending["peptide"]
        pdet = P.detect_columns(pd_)
        pepc = b.get("pep_col") or pdet["peptide_col"]
        ppc = b.get("pep_prot_col") or pdet["protein_col"]
        pgc = b.get("pep_gene_col") or pdet["gene_col"]
        pcand = [c for c in pdet["numeric_cols"] if (flt in c if flt else True)]
        pmp = P.match_samples(pcand, list(X.columns), flt)
        if pepc and ppc and len(pmp) >= 3:
            num = pd_[list(pmp)].apply(pd.to_numeric, errors="coerce")
            num.columns = [pmp[c] for c in pmp]
            num = num.where(num > 0)
            num["__pep"] = pd_[pepc].astype(str).values
            agg = num.groupby("__pep").sum(min_count=1)
            first = pd_.groupby(pd_[pepc].astype(str)).agg({ppc: "first", **({pgc: "first"} if pgc else {})})
            agg = agg.loc[agg.notna().any(axis=1)]
            s.pep_raw = agg.reindex(columns=list(X.columns))
            s.pep_ann = pd.DataFrame({"Peptide": agg.index, "Protein": first.loc[agg.index, ppc].astype(str).values,
                                      "Gene": first.loc[agg.index, pgc].astype(str).values if pgc else ""},
                                     index=agg.index)
            pep_report = {"n_peptides": int(agg.shape[0]), "matched": len(pmp), "peptide_col": pepc,
                          "protein_col": ppc}
            s.params["mapping"]["peptide"] = pep_report
    colors_payload(s)
    s.methods["1_input"] = (
        f"Protein-level quantities ({s.params['mapping']['files'].get('data')}) for {X.shape[0]} protein groups "
        f"across {X.shape[1]} runs were matched to sample metadata ({len(meta.columns) - 1} annotation columns)"
        + (f"; {pep_report['n_peptides']} peptides were imported from the precursor/peptide matrix." if pep_report else ".")
    )
    return ok({
        "matched": len(mp), "unmatched_data": unmatched_data[:50], "unmatched_meta": unmatched_meta[:50],
        "n_unmatched_data": len(unmatched_data), "n_unmatched_meta": len(unmatched_meta),
        "mapping": [{"data_column": k, "metadata_run": v, "label": meta.at[v, "Label"]} for k, v in list(mp.items())[:500]],
        "n_features": X.shape[0], "peptide": pep_report, **state_payload(s)})


def state_payload(s: Session):
    if s.meta is None:
        return {"ready": False}
    m = s.meta
    levels = {c: sorted(m.loc[s.active, c].dropna().astype(str).unique().tolist(), key=str)
              for c in s.group_cols + (["Cluster"] if "Cluster" in m else [])}
    return {"ready": True, "group_cols": s.group_cols + (["Cluster"] if "Cluster" in m else []),
            "num_cols": s.num_cols, "levels": levels, "colors": s.colors,
            "n_samples": len(s.meta), "n_active": len(s.active), "n_features": int(s.prot_raw.shape[0]),
            "has_peptides": s.pep_raw is not None, "processed": s.proc is not None,
            "has_embedding": bool(s.emb), "removed": [{"sample": k, "label": s.meta.at[k, "Label"], "reason": v}
                                                      for k, v in s.removed.items()],
            "meta_preview": records(m.reset_index().rename(columns={m.index.name or "index": "Run"}).astype(str), 300)}


@app.get("/api/state")
def state(x_session: str = Header(None)):
    s = get_session(x_session)
    return ok(state_payload(s))


@app.post("/api/colors")
@one_at_a_time
def set_colors(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    for col, mp in b.items():
        s.colors.setdefault(col, {}).update(mp)
        for v in mp:
            s.user_colors.add((col, v))
    return ok({"colors": s.colors})


@app.get("/api/features")
def features(q: str = "", level: str = "protein", x_session: str = Header(None)):
    s = get_session(x_session)
    need(s)
    ann = s.prot_ann if level == "protein" else s.pep_ann
    if ann is None:
        return ok({"items": []})
    idx = (s.proc if level == "protein" else s.proc_pep)
    ann = ann.loc[ann.index.intersection(idx.index)] if idx is not None else ann
    ql = q.lower()
    hits = ann[ann.index.str.lower().str.contains(ql, regex=False) |
               ann["Gene"].astype(str).str.lower().str.contains(ql, regex=False)] if q else ann
    return ok({"items": [{"id": i, "label": l} for i, l in zip(hits.index[:30], flabel(s, hits.index[:30], level))]})


# ----------------------------------------------------------------------------
# Metadata explorer
# ----------------------------------------------------------------------------
@app.post("/api/meta/explore")
@one_at_a_time
def meta_explore(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s)
    m = s.m()
    figs = {}
    cols = s.group_cols
    if cols:
        n = len(cols)
        fig = make_subplots(rows=1, cols=n, subplot_titles=cols, horizontal_spacing=0.06)
        for i, c in enumerate(cols):
            vc = m[c].astype(str).value_counts().sort_index()
            cm = F.colmap(s.colors, c, vc.index)
            fig.add_trace(go.Bar(x=vc.index, y=vc.values, marker_color=[cm[v] for v in vc.index],
                                 text=vc.values, textposition="outside", showlegend=False, name=c), row=1, col=i + 1)
        F.layout(fig, "Samples per group", legend=False, height=360)
        figs["counts"] = F.fj(fig)
    hier = [c for c in (b.get("hierarchy") or cols[:3]) if c in m]
    if hier:
        d = m[hier].astype(str).copy()
        d["n"] = 1
        g = d.groupby(hier).size().reset_index(name="n")
        ids, labels, parents, values, colors = [], [], [], [], []
        top = hier[0]
        cm0 = F.colmap(s.colors, top, g[top].unique())
        for lvl in range(len(hier)):
            gg = g.groupby(hier[:lvl + 1])["n"].sum().reset_index()
            for _, r in gg.iterrows():
                path = "/".join(str(r[h]) for h in hier[:lvl + 1])
                ids.append(path)
                labels.append(str(r[hier[lvl]]))
                parents.append("/".join(str(r[h]) for h in hier[:lvl]) if lvl else "")
                values.append(int(r["n"]))
                cml = F.colmap(s.colors, hier[lvl], m[hier[lvl]].astype(str).unique())
                colors.append(cml.get(str(r[hier[lvl]]), cm0.get(str(r[top]))))
        fig = go.Figure(go.Sunburst(ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
                                    marker=dict(colors=colors, line=dict(width=1, color="rgba(255,255,255,.6)")),
                                    insidetextorientation="radial",
                                    hovertemplate="%{id}<br>%{value} samples<extra></extra>"))
        F.layout(fig, "Design hierarchy: " + " → ".join(hier), legend=False, height=460)
        fig.update_layout(margin=dict(l=10, r=10, t=50, b=10))
        figs["sunburst"] = F.fj(fig)
        if len(hier) >= 2:
            # Sankey of design flow
            nodes, idx = [], {}
            for h in hier:
                for v in sorted(m[h].astype(str).unique()):
                    idx[(h, v)] = len(nodes)
                    nodes.append((h, v))
            src, tgt, val = [], [], []
            for a, bb in zip(hier[:-1], hier[1:]):
                ct = m.groupby([m[a].astype(str), m[bb].astype(str)]).size()
                for (va, vb), n in ct.items():
                    src.append(idx[(a, va)]); tgt.append(idx[(bb, vb)]); val.append(int(n))
            ncol = [F.colmap(s.colors, h, m[h].astype(str).unique()).get(v) for h, v in nodes]
            fig = go.Figure(go.Sankey(node=dict(label=[v for _, v in nodes], color=ncol, pad=14, thickness=16),
                                      link=dict(source=src, target=tgt, value=val, color="rgba(150,150,150,0.35)")))
            F.layout(fig, "Sample flow across metadata layers", legend=False, height=420)
            figs["sankey"] = F.fj(fig)
    x, y = b.get("x"), b.get("y")
    if x in m and y in m and x != y:
        ct = pd.crosstab(m[y].astype(str), m[x].astype(str))
        fig = F.heatmap(ct.values, ct.columns.tolist(), ct.index.tolist(), f"Design balance: {y} × {x}",
                        scale="Blues", cbar="n", xt=x, yt=y, text=ct.values)
        figs["crosstab"] = F.fj(fig)
    if len(cols) >= 2:
        V = np.array([[1.0 if a == c else P.cramers_v(m[a], m[c]) for c in cols] for a in cols])
        fig = F.heatmap(V, cols, cols, "Confounding check (Cramér's V)", scale="Reds", zmin=0, zmax=1,
                        cbar="V", text=np.round(V, 2))
        figs["cramers"] = F.fj(fig)
    for c in s.num_cols:
        fig = F.violin_groups(m.assign(**{c: m[c].astype(float)}), c, b.get("x") if b.get("x") in cols else None,
                              s.colors, f"{c} distribution", yt=c)
        figs[f"num_{c}"] = F.fj(fig)
    return ok({"figs": figs, **state_payload(s)})


# ----------------------------------------------------------------------------
# QC
# ----------------------------------------------------------------------------
@app.post("/api/qc")
@one_at_a_time
def qc(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s)
    grp = b.get("group") if b.get("group") in s.meta else None
    min_pep = int(b.get("min_pep", 3))
    cv_thr = float(b.get("cv_thr", 0.4))
    nmads = float(b.get("nmads", 3))
    size_col = b.get("size_col")
    ctrl_col, ctrl_vals = b.get("control_col"), set(b.get("control_vals") or [])
    X = s.prot_raw[s.active]
    m = s.m()
    q = P.per_sample_qc(X)
    q["Label"] = m["Label"]
    if s.pep_raw is not None:
        Pp = s.pep_raw[s.active]
        q["n_peptides"] = Pp.notna().sum()
        q["median_CV"] = P.median_cv_per_cell(Pp, s.pep_ann["Protein"], min_pep)
    for c in s.group_cols + s.num_cols:
        q[c] = m[c]
    is_ctrl = m[ctrl_col].astype(str).isin(ctrl_vals) if ctrl_col in m and ctrl_vals else pd.Series(False, index=m.index)
    cells = ~is_ctrl
    lo_n, _ = P.mad_bounds(np.log10(q.loc[cells, "n_features"].clip(lower=1)), nmads)
    lo_t, hi_t = P.mad_bounds(q.loc[cells, "log10_TIC"], nmads)
    flags = {}
    for smp in q.index:
        r = []
        if is_ctrl[smp]:
            r.append("control sample")
        else:
            if np.log10(max(q.at[smp, "n_features"], 1)) < lo_n:
                r.append("low IDs")
            t = q.at[smp, "log10_TIC"]
            if t < lo_t or t > hi_t:
                r.append("TIC outlier")
            if "median_CV" in q and pd.notna(q.at[smp, "median_CV"]) and q.at[smp, "median_CV"] > cv_thr:
                r.append("high median CV")
        if r:
            flags[smp] = ", ".join(r)
    s.flags = flags
    q["QC_flag"] = pd.Series(flags).reindex(q.index).fillna("")
    s.qc = q
    figs = {}
    figs["ids"] = F.fj(F.violin_groups(q, "n_features", grp, s.colors, "Protein groups identified per sample",
                                       yt="# protein groups", hline=10 ** lo_n))
    if "n_peptides" in q:
        figs["peps"] = F.fj(F.violin_groups(q, "n_peptides", grp, s.colors, "Peptides identified per sample",
                                            yt="# peptides"))
        figs["cv"] = F.fj(F.violin_groups(q.dropna(subset=["median_CV"]), "median_CV", ctrl_col if ctrl_col in m and ctrl_vals else grp,
                                          s.colors, f"Median CV of peptides per protein (≥{min_pep} peptides)",
                                          yt="median CV", hline=cv_thr))
    figs["tic"] = F.fj(F.violin_groups(q, "log10_TIC", grp, s.colors, "Total ion intensity (TIC) per sample",
                                       yt="log10 TIC"))
    sc = q.assign(Flag=np.where(q["QC_flag"] != "", "Flagged", "Pass"))
    s.colors.setdefault("Flag", {"Pass": "#0072B2", "Flagged": "#E11D48"})
    figs["tic_vs_ids"] = F.fj(F.scatter_groups(sc, "log10_TIC", "n_features", "Flag", None, s.colors,
                                               "TIC vs identifications", "log10 TIC", "# protein groups", size=8))
    xs, ys = P.completeness_curve(X.loc[:, cells[cells].index])
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", fill="tozeroy", line=dict(color=F.PALETTE[0], width=2)))
    for t in (25, 50, 75, 100):
        fig.add_annotation(x=t, y=ys[t], text=f"{ys[t]} @ {t}%", showarrow=True, arrowhead=0, ay=-25)
    figs["completeness"] = F.fj(F.layout(fig, "Data completeness", "% of cells with valid value (≥)",
                                         "# protein groups", legend=False))
    Lc = np.log2(X.loc[:, cells[cells].index])
    mean_int = Lc.mean(axis=1)
    miss = Lc.isna().mean(axis=1) * 100
    fig = go.Figure(go.Scattergl(x=mean_int, y=miss, mode="markers",
                                 marker=dict(size=5, color=miss, colorscale="Plasma", opacity=0.7, showscale=False),
                                 text=flabel(s, Lc.index), hovertemplate="%{text}<br>%{x:.2f}, %{y:.1f}%<extra></extra>"))
    rho = pd.Series(mean_int).corr(pd.Series(miss), method="spearman")
    figs["mnar"] = F.fj(F.layout(fig, f"Missingness vs abundance (Spearman ρ = {rho:.2f})",
                                 "mean log2 intensity (observed)", "% missing", legend=False))
    rk = mean_int.sort_values(ascending=False)
    lab = flabel(s, rk.index)
    fig = go.Figure(go.Scattergl(x=np.arange(1, len(rk) + 1), y=rk.values, mode="markers", text=lab,
                                 marker=dict(size=4, color=F.PALETTE[0]), hovertemplate="%{text}<br>rank %{x}<extra></extra>"))
    n_lab = len(rk)
    for j, i in enumerate(range(min(6, n_lab))):
        fig.add_annotation(x=i + 1, y=rk.values[i], text=lab[i], showarrow=True, arrowhead=0, arrowwidth=0.7,
                           ax=60 + 10 * j, ay=-6 + 16 * j, xanchor="left", font=dict(size=9))
    for frac in (0.25, 0.5, 0.75):
        i = int(frac * (n_lab - 1))
        fig.add_annotation(x=i + 1, y=rk.values[i], text=lab[i], showarrow=True, arrowhead=0, arrowwidth=0.7,
                           ax=0, ay=-28, font=dict(size=9))
    figs["rank"] = F.fj(F.layout(fig, f"Dynamic range ({rk.max() - rk.min():.1f} log2 units)", "abundance rank",
                                 "mean log2 intensity", legend=False))
    order = list(q.index)
    if grp:
        order = sorted(order, key=lambda i: (str(m.at[i, grp]), i))
    if len(order) > 300:
        order = [order[i] for i in np.linspace(0, len(order) - 1, 300).astype(int)]
    J = P.jaccard(X[order])
    labs = m.loc[order, "Label"].astype(str).tolist()
    figs["jaccard"] = F.fj(F.heatmap(J, labs, labs, "Identification overlap (Jaccard index)", scale="Viridis",
                                     zmin=0, zmax=1, cbar="Jaccard", showx=len(order) <= 60, showy=len(order) <= 60))
    C = np.log2(X[order]).corr(min_periods=20).values
    figs["corr"] = F.fj(F.heatmap(C, labs, labs, "Sample–sample correlation (Pearson, log2)", scale="RdBu_r",
                                  cbar="r", showx=len(order) <= 60, showy=len(order) <= 60, zmax=1))
    if size_col in s.num_cols:
        d = q.loc[cells].dropna(subset=[size_col])
        if len(d) > 3:
            r = np.corrcoef(d[size_col].astype(float), d["log10_TIC"])[0, 1]
            fig = F.scatter_groups(d, size_col, "log10_TIC", grp, None, s.colors,
                                   f"Cell size proxy: TIC vs {size_col} (r = {r:.2f})", size_col, "log10 TIC")
            figs["size"] = F.fj(fig)
    s.methods["2_qc"] = (
        f"Per-sample QC used the number of identified protein groups, total intensity (TIC)"
        + (f" and the median coefficient of variation of peptides mapping to the same protein (≥{min_pep} peptides; "
           f"SCoPE2/scp approach; threshold {cv_thr})" if "median_CV" in q else "")
        + f". Samples outside median ± {nmads:g}×MAD were flagged."
    )
    tbl = q.reset_index().rename(columns={q.index.name or "index": "Run"})
    return ok({"figs": figs, "table": records(tbl), "n_flagged": len(flags),
               "summary": {"median_ids": float(q["n_features"].median()), "median_cv": float(q["median_CV"].median()) if "median_CV" in q else None,
                           "n_cells": int(cells.sum()), "n_controls": int(is_ctrl.sum())}})


# ----------------------------------------------------------------------------
# Outliers
# ----------------------------------------------------------------------------
@app.post("/api/outliers/pca")
@one_at_a_time
def outlier_pca(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s)
    L = np.log2(s.prot_raw[s.active])
    L = L.loc[L.notna().mean(axis=1) >= 0.3] if L.shape[0] > 50 else L
    L = L - L.median() + L.median().median()
    sc, evr = P.pca(L, 5)
    m = s.m()
    df = m.copy()
    df["PC1"], df["PC2"] = sc[:, 0], sc[:, 1]
    fill = b.get("fill") if b.get("fill") in m else None
    border = b.get("border") if b.get("border") in m else None
    fig = F.scatter_groups(df, "PC1", "PC2", fill, border, s.colors, "PCA of active samples (lasso-select to remove)",
                           f"PC1 ({evr[0] * 100:.1f}%)", f"PC2 ({evr[1] * 100:.1f}%)",
                           size=b.get("size", 10), alpha=b.get("alpha", 0.85), border=b.get("bsize", 1.5),
                           flagged=[k for k in s.flags if k in s.active])
    fig.update_layout(dragmode="lasso")
    flags = [{"sample": k, "label": s.meta.at[k, "Label"], "reason": v} for k, v in s.flags.items() if k in s.active]
    return ok({"figs": {"pca": F.fj(fig)}, "flags": flags, **state_payload(s)})


def _invalidate(s: Session):
    s.proc = s.proc_pep = s.proc_detect = s.proc_pep_detect = None
    s.pcs = None
    s.emb = {}
    s.de = s.de_pep = s.markers = s.biomarker = None
    if "Cluster" in s.meta:
        s.meta = s.meta.drop(columns="Cluster")


@app.post("/api/outliers/remove")
@one_at_a_time
def outlier_remove(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s)
    lab2key = {v: k for k, v in s.meta["Label"].items()}
    keys = []
    for x in b.get("samples", []):
        x = str(x).strip()
        k = x if x in s.meta.index else lab2key.get(x)
        if k and k in s.active:
            keys.append(k)
    keys = list(dict.fromkeys(keys))
    if not keys:
        raise HTTPException(400, "No matching active samples.")
    if len(s.active) - len(keys) < 4:
        raise HTTPException(400, "At least 4 samples must remain.")
    s.history.append((list(s.active), dict(s.removed)))
    reason = b.get("reason") or "manual"
    for k in keys:
        s.removed[k] = s.flags.get(k, reason) if reason == "auto" else reason
    s.active = [a for a in s.active if a not in keys]
    _invalidate(s)
    s.methods["3_outliers"] = f"{len(s.removed)} samples were excluded after QC/outlier review ({len(s.active)} retained)."
    return ok({"removed": len(keys), **state_payload(s)})


@app.post("/api/outliers/undo")
def outlier_undo(x_session: str = Header(None)):
    s = get_session(x_session)
    need(s)
    if not s.history:
        raise HTTPException(400, "Nothing to undo.")
    s.active, s.removed = s.history.pop()
    _invalidate(s)
    return ok(state_payload(s))


@app.post("/api/outliers/reset")
def outlier_reset(x_session: str = Header(None)):
    s = get_session(x_session)
    need(s)
    s.history.append((list(s.active), dict(s.removed)))
    s.active, s.removed = list(s.meta.index), {}
    _invalidate(s)
    s.methods.pop("3_outliers", None)
    return ok(state_payload(s))


# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
def _filtered(s: Session, b, X):
    grp = s.meta.loc[X.columns, b["filter_group"]] if b.get("filter_mode") == "group" and b.get("filter_group") in s.meta else None
    return P.filter_features(X, float(b.get("min_valid", 50)), b.get("filter_mode", "global"), grp,
                             bool(b.get("drop_contam", True)))


@app.post("/api/preprocess/elbow")
@one_at_a_time
def elbow(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s)
    X = _filtered(s, b, s.prot_raw[s.active])
    L = P.normalize(X, b.get("norm", "median"), False)
    ks, errs, best = P.knn_elbow(L)
    fig = go.Figure(go.Scatter(x=ks, y=errs, mode="lines+markers", marker=dict(size=9, color=F.PALETTE[3]),
                               line=dict(color=F.PALETTE[3])))
    fig.add_vline(x=best, line_dash="dash", line_color=F.NEUTRAL, annotation_text=f"best k = {best}")
    F.layout(fig, "kNN imputation elbow (masked-value RMSE)", "k (neighbouring cells)", "RMSE (log2)", legend=False)
    return ok({"figs": {"elbow": F.fj(fig)}, "best_k": best})


def _batch_spec(s: Session, b: dict):
    bcols = [c for c in (b.get("batch_cols") or ([b["batch_col"]] if b.get("batch_col") else [])) if c in s.meta]
    pcols = [c for c in (b.get("protect_cols") or ([b["protect_col"]] if b.get("protect_col") else [])) if c in s.meta and c not in bcols]
    ccols = [c for c in (b.get("covar_cols") or []) if c in s.meta]
    return bcols, pcols, ccols


def _apply_batch(s: Session, L: pd.DataFrame, b: dict):
    meth = b.get("batch_method", "none")
    bcols, pcols, ccols = _batch_spec(s, b)
    if meth == "none" or (not bcols and not ccols):
        return L
    m = s.meta.loc[L.columns]
    try:
        if meth in ("combat", "combat_mean"):
            if not bcols:
                raise ValueError("ComBat needs at least one batch column.")
            batch = m[bcols].astype(str).agg("|".join, axis=1)
            Pm, _ = P.design_matrix(m, pcols, s.num_cols)
            return P.combat(L, batch, Pm, mean_only=(meth == "combat_mean"))
        if meth == "center":
            out = L
            for c in bcols:
                out = P.remove_batch(out, m[c], None, "center")
            return out
        return P.remove_batch_multi(L, s.meta, bcols, ccols, pcols, s.num_cols)
    except ValueError as e:
        raise HTTPException(400, str(e))


def _run_chain(s: Session, X: pd.DataFrame, b: dict, batch_ok=True):
    X = _filtered(s, b, X)
    L = P.normalize(X, b.get("norm", "median"), bool(b.get("row_center", False)))
    detect = L.notna()
    early = batch_ok and b.get("batch_stage") == "before" and b.get("batch_method") in ("linear", "center")
    s._pre_batch = L if early else None
    if early:
        L = _apply_batch(s, L, b)
    imp = b.get("impute", "knn")
    if imp == "hybrid":
        Li = P.impute_hybrid(L, k=b.get("k", 5), thr=float(b.get("hybrid_thr", 50)), shift=b.get("shift", 1.8), width=b.get("width", 0.3))
    else:
        Li = P.impute(L, imp, k=b.get("k", 5), shift=b.get("shift", 1.8), width=b.get("width", 0.3))
    Lb = Li if (early or not batch_ok) else _apply_batch(s, Li, b)
    return L, Li, Lb, detect


@app.post("/api/preprocess")
@one_at_a_time
def preprocess(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s)
    X0 = s.prot_raw[s.active]
    bcols, pcols, ccols = _batch_spec(s, b)
    warns = []
    if b.get("batch_method", "none") != "none":
        errs, warns = P.confounding_report(s.m(), bcols, pcols)
        if errs and not b.get("force"):
            raise HTTPException(400, " ".join(errs) + " Remove the protected column, choose another batch column, or tick 'Correct anyway'.")
        warns = errs + warns
    L, Li, Lb, detect = _run_chain(s, X0, b)
    s.proc, s.proc_detect = Lb, detect
    s.pcs = None
    s.emb = {}
    s.de = s.markers = s.biomarker = None
    if s.pep_raw is not None and b.get("process_peptides", True):
        bp = dict(b)
        if bp.get("impute") == "knn" and s.pep_raw.shape[0] > 15000:
            bp["impute"] = "minprob"
        _, _, pb, pdet = _run_chain(s, s.pep_raw[s.active], bp)
        s.proc_pep, s.proc_pep_detect = pb, pdet
    s.params["preprocess"] = b
    m = s.m()
    fill = b.get("fill") if b.get("fill") in m else None
    border = b.get("border") if b.get("border") in m else None
    figs = {}
    figs["box_raw"] = F.fj(F.sample_boxes(np.log2(X0), m, fill, border, s.colors, "Before: raw log2 intensities"))
    figs["box_proc"] = F.fj(F.sample_boxes(Lb, m, fill, border, s.colors, "After: processed data"))
    figs["dens_raw"] = F.fj(F.density_overlay(np.log2(X0), m, fill, s.colors, "Before: intensity densities"))
    figs["dens_proc"] = F.fj(F.density_overlay(Lb, m, fill, s.colors, "After: intensity densities"))
    # missingness map
    Dm = detect.copy()
    order_r = Dm.sum(axis=1).sort_values(ascending=False).index
    order_c = sorted(Dm.columns, key=lambda c: (str(m.at[c, fill]) if fill else "", -Dm[c].sum()))
    Dm = Dm.loc[order_r, order_c]
    if Dm.shape[0] > 600:
        Dm = Dm.iloc[np.linspace(0, Dm.shape[0] - 1, 600).astype(int)]
    figs["missing"] = F.fj(F.heatmap(Dm.values.astype(int), m.loc[order_c, "Label"].tolist(), flabel(s, Dm.index),
                                     f"Detection map after filtering ({detect.values.mean() * 100:.1f}% complete)",
                                     scale=[[0, "rgba(200,200,200,0.25)"], [1, F.PALETTE[0]]], zmin=0, zmax=1,
                                     cbar="detected", showx=False, showy=False))
    if b.get("impute") not in (None, "none"):
        imp_vals = Li.values[~detect.values]
        obs_vals = Li.values[detect.values]
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=obs_vals, name="observed", opacity=0.65, marker_color=F.PALETTE[0], nbinsx=80))
        fig.add_trace(go.Histogram(x=imp_vals, name="imputed", opacity=0.65, marker_color=F.PALETTE[3], nbinsx=80))
        fig.update_layout(barmode="overlay")
        figs["imputed"] = F.fj(F.layout(fig, "Observed vs imputed value distribution", "log2 intensity", "count"))
    # variance partition + batch PCA before/after
    factors = s.group_cols + s.num_cols
    sc0, ev0 = P.pca(s._pre_batch if getattr(s, "_pre_batch", None) is not None else Li, 10)
    v0, k0, cov0 = P.variance_by_factor(sc0, ev0, m, factors)
    bc = bcols[0] if bcols else (fill or None)
    mix = {}
    if bcols:
        mix["before"] = P.mixing_metrics(sc0[:, :min(10, sc0.shape[1])], m[bcols[0]].astype(str).values)
    if pcols:
        mix["bio_before"] = P.mixing_metrics(sc0[:, :min(10, sc0.shape[1])], m[pcols[0]].astype(str).values)
    if b.get("batch_method", "none") != "none" and (bcols or ccols):
        sc1, ev1 = P.pca(Lb if getattr(s, "_pre_batch", None) is None else Li, 10)
        v1, _, _ = P.variance_by_factor(sc1, ev1, m, factors)
    else:
        sc1, ev1, v1 = sc0, ev0, v0
    if bcols:
        mix["after"] = P.mixing_metrics(sc1[:, :min(10, sc1.shape[1])], m[bcols[0]].astype(str).values)
    if pcols:
        mix["bio_after"] = P.mixing_metrics(sc1[:, :min(10, sc1.shape[1])], m[pcols[0]].astype(str).values)
    if v0:
        keys = list(v0)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=keys, y=[v0[k] for k in keys], name="before batch correction", marker_color=F.NEUTRAL))
        fig.add_trace(go.Bar(x=keys, y=[v1.get(k, 0) for k in keys], name="after", marker_color=F.PALETTE[0]))
        figs["varpart"] = F.fj(F.layout(fig, f"Variance explained by metadata (top {k0} PCs, {cov0:.0f}% of total)",
                                        "", "% variance (weighted R²)", barmode="group"))
    if bc:
        for tag, sc, ev in (("pca_before", sc0, ev0), ("pca_after", sc1, ev1)):
            df = m.copy(); df["PC1"], df["PC2"] = sc[:, 0], sc[:, 1]
            figs[tag] = F.fj(F.scatter_groups(df, "PC1", "PC2", bc, border, s.colors,
                                              ("Before" if tag == "pca_before" else "After") + f" batch correction – coloured by {bc}",
                                              f"PC1 ({ev[0] * 100:.1f}%)", f"PC2 ({ev[1] * 100:.1f}%)", size=8))
    norm_txt = {"median": "median-centred per cell", "tic": "total-intensity (TIC) normalised", "quantile": "quantile normalised",
                "none": "not normalised"}[b.get("norm", "median")]
    imp_txt = {"knn": f"k-nearest-neighbour imputation across cells (k = {b.get('k', 5)})",
               "minprob": f"MinProb imputation (down-shift {b.get('shift', 1.8)} SD, width {b.get('width', 0.3)})",
               "hybrid": f"hybrid imputation (MinProb for proteins missing in >{b.get('hybrid_thr', 50)}% of cells, kNN with k = {b.get('k', 5)} otherwise)",
               "halfmin": "half-minimum imputation", "median": "protein-median imputation", "none": "no imputation"}[b.get("impute", "knn")]
    bm_txt = {"linear": "a linear model (limma removeBatchEffect-style)", "center": "per-batch mean centring",
              "combat": "parametric empirical-Bayes ComBat (location and scale)", "combat_mean": "empirical-Bayes ComBat (location only)"}
    s.methods["4_preprocess"] = (
        f"Protein groups quantified in <{b.get('min_valid', 50)}% of cells"
        f"{' in every ' + str(b.get('filter_group')) if b.get('filter_mode') == 'group' else ''} were removed"
        f"{' together with contaminants' if b.get('drop_contam', True) else ''}, leaving {L.shape[0]} proteins. Data were "
        f"log2-transformed, {norm_txt}{', protein-centred' if b.get('row_center') else ''}, followed by {imp_txt}."
        + (f" Batch effects ({', '.join(bcols + ccols)}) were removed {'before' if b.get('batch_stage') == 'before' and b.get('batch_method') in ('linear', 'center') else 'after'} imputation using "
           f"{bm_txt.get(b.get('batch_method'), b.get('batch_method'))}"
           f"{' while protecting ' + ', '.join(pcols) if pcols else ''}." if b.get("batch_method", "none") != "none" else "")
    )
    return ok({"figs": figs, "metrics": {
        "features_before": int(X0.shape[0]), "features_after": int(L.shape[0]), "samples": int(L.shape[1]),
        "missing_before": float(X0.isna().values.mean() * 100), "missing_after_filter": float(L.isna().values.mean() * 100),
        "missing_final": float(Lb.isna().values.mean() * 100),
        "peptides_after": int(s.proc_pep.shape[0]) if s.proc_pep is not None else None}, "mixing": mix,
        "warnings": warns, **state_payload(s)})


# ----------------------------------------------------------------------------
# Embedding & clustering
# ----------------------------------------------------------------------------
def _compute_pcs(s: Session, b: dict):
    L = s.proc
    n_hvg = int(b.get("n_hvg") or 0)
    if n_hvg and n_hvg < L.shape[0]:
        L = L.loc[L.var(axis=1).sort_values(ascending=False).index[:n_hvg]]
    if b.get("scale"):
        L = L.sub(L.mean(axis=1), axis=0).div(L.std(axis=1).replace(0, 1), axis=0).clip(-10, 10)
    sc, ev = P.pca(L, max(int(b.get("n_pcs", 15)), 30))
    s.pcs_raw = sc
    hcols = [c for c in (b.get("harmony_cols") or []) if c in s.meta]
    if hcols:
        sc = sc.copy()
        k = min(int(b.get("n_pcs", 15)), sc.shape[1])
        sc[:, :k] = P.harmony(sc[:, :k], s.meta.loc[s.proc.columns], hcols)
    s.pcs, s.pcs_evr, s.pcs_harmony = sc, ev, hcols
    return sc


def _ensure_pcs(s: Session, n_pcs):
    if s.pcs is None or s.pcs.shape[1] < n_pcs:
        _compute_pcs(s, {"n_pcs": n_pcs, **(s.params.get("embedding") or {})})
    return s.pcs[:, :min(n_pcs, s.pcs.shape[1])]


@app.post("/api/embed")
@one_at_a_time
def embed(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    n_pcs = int(b.get("n_pcs", 15))
    _compute_pcs(s, b)
    pcs = s.pcs[:, :min(n_pcs, s.pcs.shape[1])]
    figs = {}
    mix = {}
    if s.pcs_harmony:
        lab = s.meta.loc[s.proc.columns, s.pcs_harmony[0]].astype(str).values
        mix = {"before": P.mixing_metrics(s.pcs_raw[:, :n_pcs], lab), "after": P.mixing_metrics(pcs, lab),
               "col": s.pcs_harmony[0]}
    ev = s.pcs_evr
    fig = go.Figure()
    fig.add_trace(go.Bar(x=np.arange(1, len(ev) + 1), y=ev * 100, marker_color=F.PALETTE[0], name="per PC"))
    fig.add_trace(go.Scatter(x=np.arange(1, len(ev) + 1), y=np.cumsum(ev) * 100, mode="lines+markers",
                             name="cumulative", yaxis="y2", line=dict(color=F.PALETTE[1])))
    fig.add_vline(x=n_pcs + 0.5, line_dash="dash", line_color=F.NEUTRAL)
    F.layout(fig, "Scree plot", "principal component", "% variance",
             yaxis2=dict(overlaying="y", side="right", title="cumulative %", range=[0, 100], showgrid=False))
    figs["scree"] = F.fj(fig)
    for meth in b.get("methods", ["umap"]):
        co = P.embed(pcs, meth, n_neighbors=int(b.get("n_neighbors", 15)), min_dist=float(b.get("min_dist", 0.3)),
                     perplexity=float(b.get("perplexity", 30)))
        s.emb[meth] = pd.DataFrame(co, index=s.proc.columns, columns=["D1", "D2"])
    s.params["embedding"] = b
    s.methods["5_embed"] = (f"Principal component analysis was performed on the processed matrix"
                            + (f" restricted to the {b.get('n_hvg')} most variable proteins" if b.get("n_hvg") else "")
                            + (" after scaling each protein to unit variance" if b.get("scale") else "")
                            + (f", corrected with Harmony for {', '.join(s.pcs_harmony)}" if s.pcs_harmony else "")
                            + f"; the first {n_pcs} PCs were "
                            f"used for {', '.join(x.upper() if x != 'tsne' else 't-SNE' for x in b.get('methods', ['umap']))}"
                            + (f" (n_neighbors = {b.get('n_neighbors', 15)}, min_dist = {b.get('min_dist', 0.3)})" if "umap" in b.get("methods", []) else "")
                            + ".")
    return ok({"figs": figs, "methods": list(s.emb), "mixing": mix, **state_payload(s)})


AXN = {"umap": "UMAP", "tsne": "t-SNE", "pca": "PC"}


@app.post("/api/embed/plot")
@one_at_a_time
def embed_plot(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    meth = b.get("method", "umap")
    if meth not in s.emb:
        raise HTTPException(400, "Compute the embedding first.")
    E = s.emb[meth]
    m = s.m().loc[E.index]
    df = m.copy()
    df["D1"], df["D2"] = E["D1"].values, E["D2"].values
    ax = AXN.get(meth, meth)
    xt, yt = f"{ax}1", f"{ax}2"
    if meth == "pca" and s.pcs_evr is not None:
        xt, yt = f"PC1 ({s.pcs_evr[0] * 100:.1f}%)", f"PC2 ({s.pcs_evr[1] * 100:.1f}%)"
    size, alpha, bsz = b.get("size", 9), b.get("alpha", 0.85), b.get("bsize", 1.2)
    border = b.get("border") if b.get("border") in m else None
    feats = b.get("features") or []
    mode = b.get("color_mode", "group")
    figs = {}
    if mode == "feature" and feats:
        level = b.get("level", "protein")
        M = s.proc if level == "protein" else s.proc_pep
        D = s.proc_detect if level == "protein" else s.proc_pep_detect
        ids = resolve(s, feats, level)
        if not ids:
            raise HTTPException(400, "Feature(s) not found in processed data.")
        val = M.loc[ids, E.index].mean(axis=0)
        name = flabel(s, ids, level)[0] if len(ids) == 1 else f"mean of {len(ids)} features"
        df["value"] = val.values
        if b.get("mask_undetected") and len(ids) == 1:
            df.loc[~D.loc[ids[0], E.index].values, "value"] = np.nan
        figs["embed"] = F.fj(F.scatter_continuous(df, "D1", "D2", "value", f"{ax} – {name}", "log2", border, s.colors,
                                                  size, alpha, bsz, xt=xt, yt=yt))
        g = b.get("fill") if b.get("fill") in m else None
        if g:
            figs["feature_box"] = F.fj(F.violin_groups(df.dropna(subset=["value"]), "value", g, s.colors,
                                                       f"{name} by {g}", yt="log2 intensity"))
    elif mode == "numeric" and b.get("numeric") in m:
        c = b["numeric"]
        df["value"] = pd.to_numeric(m[c], errors="coerce").values
        figs["embed"] = F.fj(F.scatter_continuous(df, "D1", "D2", "value", f"{ax} – {c}", c, border, s.colors,
                                                  size, alpha, bsz, xt=xt, yt=yt, scale="Cividis"))
    elif mode == "qc" and s.qc is not None:
        c = b.get("qc_metric", "n_features")
        df["value"] = s.qc[c].reindex(E.index).values
        figs["embed"] = F.fj(F.scatter_continuous(df, "D1", "D2", "value", f"{ax} – {c}", c, border, s.colors,
                                                  size, alpha, bsz, xt=xt, yt=yt, scale="Plasma"))
    else:
        fill = b.get("fill") if b.get("fill") in m else None
        figs["embed"] = F.fj(F.scatter_groups(df, "D1", "D2", fill, border, s.colors, f"{ax} – {fill or 'samples'}",
                                              xt, yt, size, alpha, bsz, highlight=b.get("highlight") or None))
    return ok({"figs": figs})


@app.post("/api/cluster")
@one_at_a_time
def do_cluster(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
    pcs = _ensure_pcs(s, int(b.get("n_pcs", 15)))
    lab = P.cluster(pcs, b.get("method", "louvain"), k=b.get("k", 4), resolution=float(b.get("resolution", 1.0)),
                    n_neighbors=int(b.get("n_neighbors", 15)), min_size=int(b.get("min_size", 5)))
    meta = s.meta.copy()
    meta["Cluster"] = pd.Series(lab, index=s.proc.columns, dtype=object).reindex(meta.index)
    s.meta = meta
    s.colors.pop("Cluster", None)
    colors_payload(s)
    s.markers = None
    res = {"n_clusters": int(len(set(lab) - {"Noise"}))}
    if len(set(lab)) > 1:
        res["silhouette"] = float(silhouette_score(pcs, lab))
    cmp_col = b.get("compare_col")
    figs = {}
    vc = pd.Series(lab).value_counts()
    vc = vc.reindex(sorted(vc.index, key=lambda x: (len(x), x)))
    cm = s.colors["Cluster"]
    figs["sizes"] = F.fj(F.bar(vc.index.tolist(), vc.values, "Cells per cluster", "", "# cells",
                               color=[cm.get(v, F.NEUTRAL) for v in vc.index], text=vc.values))
    if cmp_col in s.meta and cmp_col != "Cluster":
        truth = s.meta.loc[s.proc.columns, cmp_col].astype(str).values
        res["ARI"] = float(adjusted_rand_score(truth, lab))
        res["NMI"] = float(normalized_mutual_info_score(truth, lab))
        ct = pd.crosstab(pd.Series(lab, name="Cluster"), pd.Series(truth, name=cmp_col))
        ct = ct.reindex(sorted(ct.index, key=lambda x: (len(x), x)))
        frac = ct.div(ct.sum(axis=1), axis=0) * 100
        figs["confusion"] = F.fj(F.heatmap(frac.values, ct.columns.tolist(), ct.index.tolist(),
                                           f"Cluster composition by {cmp_col} (% of cluster)", scale="Blues", zmin=0, zmax=100,
                                           cbar="%", xt=cmp_col, yt="Cluster", text=ct.values))
    s.methods["6_cluster"] = (f"Cells were clustered with {b.get('method', 'louvain')} on {pcs.shape[1]} PCs"
                              + (f" (resolution {b.get('resolution', 1.0)}, {b.get('n_neighbors', 15)} nearest neighbours)" if b.get("method", "louvain") == "louvain" else "")
                              + f", yielding {res['n_clusters']} clusters"
                              + (f" (ARI vs {cmp_col} = {res['ARI']:.2f})" if "ARI" in res else "") + ".")
    return ok({"figs": figs, "metrics": res, **state_payload(s)})


# ----------------------------------------------------------------------------
# Marker discovery (one-vs-rest)
# ----------------------------------------------------------------------------
@app.post("/api/markers")
@one_at_a_time
def markers(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    level = b.get("level", "protein")
    M = s.proc if level == "protein" else s.proc_pep
    D = s.proc_detect if level == "protein" else s.proc_pep_detect
    if M is None:
        raise HTTPException(400, "No peptide-level data processed.")
    gcol = b.get("group_col", "Cluster")
    if gcol not in s.meta:
        raise HTTPException(400, f"'{gcol}' not available – run clustering or choose a metadata column.")
    grp = s.meta.loc[M.columns, gcol].astype(str)
    grp = grp[grp.notna() & (grp != "nan")]
    groups = sorted(grp.unique(), key=lambda x: (len(x), x))
    top_n = int(b.get("top_n", 5))
    rows = []
    Mv, Dv = M[grp.index].values, D.loc[M.index, grp.index].values
    labels = flabel(s, M.index, level)
    for g in groups:
        a = (grp == g).values
        if a.sum() < 2 or (~a).sum() < 2:
            continue
        r = P.two_group_test(Mv[:, a], Mv[:, ~a], "welch", min_valid=2)
        auc = P.auroc_rows(np.where(Dv[:, a], Mv[:, a], np.nan), np.where(Dv[:, ~a], Mv[:, ~a], np.nan))
        df = pd.DataFrame({"group": g, "feature": M.index, "label": labels, "log2FC": r["log2FC"], "AUROC": auc,
                           "p": r["p"], "padj": r["padj"], "pct_detected_in": Dv[:, a].mean(1) * 100,
                           "pct_detected_out": Dv[:, ~a].mean(1) * 100, "mean_in": r["meanA"], "mean_out": r["meanB"]})
        rows.append(df)
    allm = pd.concat(rows, ignore_index=True)
    allm["score"] = allm["AUROC"] * np.sign(allm["log2FC"])
    s.markers = allm
    top = (allm[(allm["log2FC"] > 0)].sort_values(["group", "AUROC", "log2FC"], ascending=[True, False, False])
           .groupby("group", sort=False).head(top_n))
    top["group"] = pd.Categorical(top["group"], groups, ordered=True)
    top = top.sort_values(["group", "AUROC"], ascending=[True, False])
    feats = list(dict.fromkeys(top["feature"]))
    flabs = flabel(s, feats, level)
    figs = {}
    # dot plot
    Z = M.loc[feats, grp.index]
    gm = pd.DataFrame({g: Z.loc[:, (grp == g).values].mean(axis=1) for g in groups})
    gz = gm.sub(gm.mean(axis=1), axis=0).div(gm.std(axis=1).replace(0, 1), axis=0)
    det = pd.DataFrame({g: D.loc[feats, grp.index].loc[:, (grp == g).values].mean(axis=1) * 100 for g in groups})
    xs, ys, sz, cz, tx = [], [], [], [], []
    for i, f in enumerate(feats):
        for g in groups:
            xs.append(g); ys.append(flabs[i]); sz.append(det.at[f, g]); cz.append(gz.at[f, g])
            tx.append(f"{flabs[i]} | {g}<br>detected {det.at[f, g]:.0f}%<br>mean z {gz.at[f, g]:.2f}")
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="markers", text=tx, hovertemplate="%{text}<extra></extra>",
                               marker=dict(size=np.sqrt(np.array(sz) / 100) * 22 + 2, color=cz, colorscale=F.DIVERGING,
                                           cmid=0, showscale=True, line=dict(width=0.5, color="rgba(0,0,0,.3)"),
                                           colorbar=dict(title=dict(text="mean z", side="right"), thickness=12)), meta="div",
                               showlegend=False))
    for p in (25, 50, 100):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{p}% detected",
                                 marker=dict(size=np.sqrt(p / 100) * 22 + 2, color=F.NEUTRAL)))
    F.layout(fig, f"Top {top_n} markers per {gcol} (size = % cells detected)", gcol, "",
             height=max(420, 18 * len(feats) + 140))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10))
    fig.update_layout(legend=dict(orientation="h", y=-0.12))
    figs["dotplot"] = F.fj(fig)
    # heatmap of cells
    order = sorted(grp.index, key=lambda c: (groups.index(grp[c]), c))
    Zc = M.loc[feats, order]
    Zc = Zc.sub(Zc.mean(axis=1), axis=0).div(Zc.std(axis=1).replace(0, 1), axis=0).clip(-2.5, 2.5)
    figs["heatmap"] = F.fj(F.annotated_heatmap(Zc, grp[order], s.colors, gcol,
                                               f"Marker expression across single cells", flabs))
    s.methods["7_markers"] = (f"One-vs-rest marker discovery per {gcol} used Welch t-tests (Benjamini–Hochberg FDR) and "
                              f"AUROC, with detection rates computed from pre-imputation values.")
    tbl = allm.sort_values(["group", "AUROC"], ascending=[True, False])
    return ok({"figs": figs, "table": records(tbl[tbl["log2FC"] > 0].groupby("group").head(200)),
               "n_total": int(len(allm))})


# ----------------------------------------------------------------------------
# Differential analysis, peptide evidence & biomarker panels
# ----------------------------------------------------------------------------
def _split(s: Session, M, gcol, ga, gb):
    if gcol not in s.meta:
        raise HTTPException(400, "Choose a grouping column.")
    g = s.meta.loc[M.columns, gcol].astype(str)
    A = g.index[g == str(ga)]
    B = g.index[(g != str(ga)) & (g != "nan")] if gb in ("__rest__", None, "") else g.index[g == str(gb)]
    if len(A) < 3 or len(B) < 3:
        raise HTTPException(400, f"Need ≥3 samples per group (got {len(A)} vs {len(B)}).")
    return list(A), list(B)


def _de_table(s: Session, M, D, A, B, method, min_valid, level, opt=None):
    opt = opt or {}
    padj_m = opt.get("padj", "BH")
    r = P.two_group_test(M[A].values, M[B].values, "welch" if method not in ("moderated", "welch", "student", "mwu") else
                         ("moderated" if method == "student" else method), min_valid)
    fc, tt, se, pv = r["log2FC"], r["t"], r["se"], r["p"]
    nA, nB = len(A), len(B)
    note = ""
    if method == "student":
        with np.errstate(all="ignore"):
            na_, nb_ = r["nA"], r["nB"]
            va, vb = np.nanvar(M[A].values, 1, ddof=1), np.nanvar(M[B].values, 1, ddof=1)
            sp = ((na_ - 1) * va + (nb_ - 1) * vb) / (na_ + nb_ - 2)
            se = np.sqrt(sp * (1 / na_ + 1 / nb_)); tt = fc / se
            pv = np.where((na_ >= min_valid) & (nb_ >= min_valid), 2 * stats.t.sf(np.abs(tt), na_ + nb_ - 2), np.nan)
    elif method in ("lm", "pseudobulk", "paired"):
        m = s.meta
        cols = A + B
        if method == "lm":
            Cm, _ = P.design_matrix(m.loc[cols], opt.get("covariates") or [], s.num_cols)
            g = np.array([1] * nA + [0] * nB)
            fc, se, tt, pv = P.lm_test(M[cols].values, g, Cm, moderated=True)
            note = f"covariates: {', '.join(opt.get('covariates') or []) or 'none'}"
        elif method == "pseudobulk":
            unit = opt.get("unit_col")
            if unit not in m:
                raise HTTPException(400, "Choose the column that identifies biological replicates (e.g. donor or sample).")
            lab = pd.Series(["A"] * nA + ["B"] * nB, index=cols)
            agg, g, u = P.pseudobulk(M[cols], m.loc[cols, unit], lab)
            Ag, Bg = list(g.index[g == "A"]), list(g.index[g == "B"])
            if len(Ag) < 2 or len(Bg) < 2:
                raise HTTPException(400, f"Pseudobulk needs ≥2 replicates per group (got {len(Ag)} vs {len(Bg)}).")
            rr = P.two_group_test(agg[Ag].values, agg[Bg].values, "moderated", 2)
            fc, tt, se, pv = rr["log2FC"], rr["t"], rr["se"], rr["p"]
            note = f"{len(Ag)} vs {len(Bg)} pseudobulk replicates by {unit}"
        else:
            pair = opt.get("pair_col")
            if pair not in m:
                raise HTTPException(400, "Choose the pairing column (e.g. donor) for the paired test.")
            try:
                fc, se, tt, pv, nu = P.paired_test(M[A], M[B], m.loc[A, pair], m.loc[B, pair], moderated=True,
                                                   min_pairs=max(3, min(min_valid, 3)))
            except ValueError as e:
                raise HTTPException(400, str(e))
            note = f"{nu} pairs by {pair}"
    elif method == "hurdle":
        DA, DB = D.loc[M.index, A].values, D.loc[M.index, B].values
        pv, zb, zc, fc_obs = P.hurdle_test(M[A].values, M[B].values, DA, DB)
        tt = zc
    elif method == "permutation":
        pv = P.permutation_test(M[A].values, M[B].values, int(opt.get("n_perm", 1000)))
    pv = np.where(np.isnan(r["p"]) & (method not in ("lm", "pseudobulk", "paired", "hurdle")), np.nan, pv)
    da, db, fp = P.detection_test(D.loc[M.index, A].values, D.loc[M.index, B].values)
    auc = P.auroc_rows(M[A].values, M[B].values)
    d_, g_ = P.effect_sizes(M[A].values, M[B].values)
    ann = s.prot_ann if level == "protein" else s.pep_ann
    df = pd.DataFrame({"feature": M.index, "label": flabel(s, M.index, level),
                       "log2FC": fc, "t": tt, "se": se, "p": pv, "padj": P.padjust(pv, padj_m),
                       "AUROC": auc, "hedges_g": g_, "meanA": r["meanA"], "meanB": r["meanB"], "pct_det_A": da, "pct_det_B": db,
                       "detection_p": fp, "detection_padj": P.padjust(fp, padj_m)})
    df.attrs["note"] = note
    if level == "peptide":
        df["protein"] = ann.loc[M.index, "Protein"].values
        df["gene"] = ann.loc[M.index, "Gene"].values
    return df


@app.post("/api/de")
@one_at_a_time
def de(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    level = b.get("level", "protein")
    M = s.proc if level == "protein" else s.proc_pep
    D = s.proc_detect if level == "protein" else s.proc_pep_detect
    if M is None:
        raise HTTPException(400, "Peptide-level data not available.")
    gcol, ga, gb = b.get("group_col"), b.get("ga"), b.get("gb", "__rest__")
    A, B = _split(s, M, gcol, ga, gb)
    method = b.get("method", "moderated")
    min_valid = int(b.get("min_valid", 3))
    opt = {"padj": b.get("padj", "BH"), "covariates": b.get("covariates") or [], "unit_col": b.get("unit_col"),
           "pair_col": b.get("pair_col"), "n_perm": b.get("n_perm", 1000)}
    df = _de_table(s, M, D, A, B, method, min_valid, level, opt)
    note = df.attrs.get("note", "")
    gbl = "rest" if gb in ("__rest__", None, "") else gb
    min_pep = int(b.get("min_peptides", 3))
    if level == "protein" and s.proc_pep is not None:
        pm = method if method != "permutation" else "welch"
        pdf = _de_table(s, s.proc_pep, s.proc_pep_detect, A, B, pm, min_valid, "peptide", opt)
        s.de_pep = pdf
        pf = s.pep_ann.loc[pdf["feature"], "Protein"].values
        prot_of = s.prot_ann["Protein"].to_dict()
        pdf = pdf.assign(_prot=pf)
        fc_map = dict(zip(df["feature"].map(prot_of), df["log2FC"]))
        pdf["_pfc"] = pdf["_prot"].map(fc_map)
        pdf["_conc"] = np.sign(pdf["log2FC"]) == np.sign(pdf["_pfc"])
        pdf["_conc_sig"] = pdf["_conc"] & (pdf["p"] < 0.05)
        agg = pdf.dropna(subset=["p"]).groupby("_prot").agg(n_peptides=("feature", "size"),
                                                            n_concordant=("_conc", "sum"),
                                                            n_concordant_sig=("_conc_sig", "sum"))
        key = df["feature"].map(prot_of)
        for c in agg.columns:
            df[c] = key.map(agg[c]).fillna(0).astype(int).values
        df["peptide_support"] = np.where(df["n_concordant_sig"] >= min_pep, "supported",
                                         np.where(df["n_peptides"] < min_pep, f"<{min_pep} peptides", "not supported"))
    s.de = df
    s.de_info = {"group_col": gcol, "A": str(ga), "B": gbl, "level": level, "method": method, "nA": len(A), "nB": len(B),
                 "note": note, "padj": opt["padj"]}
    fc_thr, p_thr, use_adj = float(b.get("fc_thr", 1)), float(b.get("p_thr", 0.05)), bool(b.get("use_adj", True))
    figs = {"volcano": F.fj(F.volcano(df, fc_thr, p_thr, f"{ga} vs {gbl} ({level}, n = {len(A)} vs {len(B)})",
                                      int(b.get("label_n", 15)), use_adj, str(ga), gbl))}
    # MA-plot
    ave = (df["meanA"] + df["meanB"]) / 2
    sig = df["padj" if use_adj else "p"] <= p_thr
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=ave[~sig], y=df["log2FC"][~sig], mode="markers", name="n.s.", meta="ns",
                               marker=dict(size=5, color=F.NEUTRAL, opacity=0.45), text=df["label"][~sig]))
    fig.add_trace(go.Scattergl(x=ave[sig], y=df["log2FC"][sig], mode="markers", name="significant", meta="up",
                               marker=dict(size=6, color=F.PALETTE[3], opacity=0.85), text=df["label"][sig]))
    fig.add_hline(y=0, line_color=F.NEUTRAL)
    figs["ma"] = F.fj(F.layout(fig, "MA plot", "average log2 intensity", "log2 fold change"))
    # Detection (on/off) plot – SCP-specific
    d = df.copy()
    d["dsig"] = d["detection_padj"] <= 0.05
    fig = go.Figure()
    for flag, name, c in ((False, "n.s.", F.NEUTRAL), (True, "detection FDR ≤ 5%", F.PALETTE[4])):
        sd = d[d["dsig"] == flag]
        fig.add_trace(go.Scattergl(x=sd["pct_det_B"], y=sd["pct_det_A"], mode="markers", name=name, text=sd["label"],
                                   marker=dict(size=6, color=c, opacity=0.7),
                                   hovertemplate="%{text}<br>%{x:.0f}% vs %{y:.0f}%<extra></extra>"))
    fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(dash="dot", color=F.NEUTRAL))
    figs["detection"] = F.fj(F.layout(fig, "Presence/absence markers (Fisher's exact test on detection)",
                                      f"% detected in {gbl}", f"% detected in {ga}"))
    s.methods["8_de"] = (f"Differential abundance between {ga} (n = {len(A)}) and {gbl} (n = {len(B)}) at the {level} level used "
                         + {"moderated": "an empirical-Bayes moderated t-test (limma-style)", "welch": "Welch's t-test",
                            "student": "Student's t-test", "mwu": "the Mann–Whitney U test",
                            "lm": f"a moderated linear model adjusting for covariates ({note.replace('covariates: ', '')})",
                            "pseudobulk": f"a moderated t-test on pseudobulk replicates ({note})",
                            "paired": f"a moderated paired t-test on pseudobulk pairs ({note})",
                            "hurdle": "a two-part hurdle test combining detection and abundance of detected values",
                            "permutation": f"a label-permutation test on Welch t ({b.get('n_perm', 1000)} permutations)"}[method]
                         + f" requiring ≥{min_valid} valid values per group, with "
                         + {"BH": "Benjamini–Hochberg", "BY": "Benjamini–Yekutieli", "bonferroni": "Bonferroni", "holm": "Holm",
                            "qvalue": "Storey q-value", "none": "no"}[opt["padj"]] + " multiple-testing correction. Detection "
                           "differences were tested with Fisher's exact test on pre-imputation presence/absence."
                         + (f" Protein-level hits were considered peptide-supported when ≥{min_pep} peptides showed a concordant, "
                            "nominally significant (p < 0.05) change." if "peptide_support" in df else ""))
    tbl = df.assign(_abs_t=df["t"].abs()).sort_values(["p", "_abs_t"], ascending=[True, False], na_position="last").drop(columns="_abs_t")
    summ = {"n_tested": int(df["p"].notna().sum()),
            "n_up": int(((df["log2FC"] >= fc_thr) & sig).sum()), "n_down": int(((df["log2FC"] <= -fc_thr) & sig).sum())}
    if "peptide_support" in df:
        summ["n_supported"] = int(((df["peptide_support"] == "supported") & sig & (df["log2FC"].abs() >= fc_thr)).sum())
    return ok({"figs": figs, "table": records(tbl.head(3000)), "summary": summ, "info": s.de_info})


@app.post("/api/feature")
@one_at_a_time
def feature_view(b: dict = Body(default={}), x_session: str = Header(None)):
    """Single-cell distribution of one feature + peptide evidence."""
    s = get_session(x_session)
    need(s, "proc")
    fid, level = b.get("feature"), b.get("level", "protein")
    M = s.proc if level == "protein" else s.proc_pep
    D = s.proc_detect if level == "protein" else s.proc_pep_detect
    r = resolve(s, [fid], level)
    fid = r[0] if r else fid
    if fid not in M.index:
        raise HTTPException(400, f"{fid} not found.")
    gcol = b.get("group_col") if b.get("group_col") in s.meta else None
    m = s.m().loc[M.columns]
    df = m.copy()
    df["value"] = M.loc[fid].values
    df["detected"] = D.loc[fid, M.columns].values
    name = flabel(s, [fid], level)[0]
    figs = {"violin": F.fj(F.violin_groups(df, "value", gcol, s.colors, f"{name} – single-cell abundance",
                                           yt="log2 intensity"))}
    posthoc = None
    if gcol and df[gcol].nunique() > 2:
        grps = [g for g in sorted(df[gcol].dropna().astype(str).unique(), key=str)
                if (df[gcol].astype(str) == g).sum() >= 2]
        arrs = [df.loc[df[gcol].astype(str) == g, "value"].dropna().values for g in grps]
        try:
            th = stats.tukey_hsd(*arrs)
            rows = []
            for i in range(len(grps)):
                for j in range(i + 1, len(grps)):
                    ci = th.confidence_interval()
                    rows.append({"group_1": grps[i], "group_2": grps[j], "diff": float(arrs[i].mean() - arrs[j].mean()),
                                 "ci_low": float(-ci.high[i, j]), "ci_high": float(-ci.low[i, j]), "p_tukey": float(th.pvalue[i, j])})
            posthoc = rows
        except Exception:
            posthoc = None
    if gcol:
        det = df.groupby(df[gcol].astype(str))["detected"].mean() * 100
        cm = F.colmap(s.colors, gcol, det.index)
        figs["det"] = F.fj(F.bar(det.index.tolist(), det.values, f"{name} – detection rate", gcol, "% cells detected",
                                 color=[cm[g] for g in det.index], text=[f"{v:.0f}%" for v in det.values]))
    if level == "protein" and s.proc_pep is not None:
        prot = s.prot_ann.at[fid, "Protein"]
        peps = s.pep_ann.index[s.pep_ann["Protein"] == prot]
        peps = [p for p in peps if p in s.proc_pep.index]
        if peps and s.de_pep is not None:
            pd_ = s.de_pep.set_index("feature").reindex(peps).dropna(subset=["log2FC"])
            pd_ = pd_.sort_values("log2FC")
            ci = 1.96 * pd_["se"].fillna(0)
            col = [F.PALETTE[3] if (p < 0.05) else F.NEUTRAL for p in pd_["p"].fillna(1)]
            fig = go.Figure(go.Scatter(x=pd_["log2FC"], y=pd_.index, mode="markers",
                                       error_x=dict(type="data", array=ci, color=F.NEUTRAL, thickness=1.2),
                                       marker=dict(size=10, color=col, symbol="diamond"),
                                       text=[f"p = {p:.2g}" for p in pd_["p"].fillna(1)],
                                       hovertemplate="%{y}<br>log2FC %{x:.2f}<br>%{text}<extra></extra>"))
            if s.de is not None and fid in set(s.de["feature"]):
                pfc = float(s.de.set_index("feature").at[fid, "log2FC"])
                fig.add_vline(x=pfc, line_dash="dash", line_color=F.PALETTE[0],
                              annotation_text=f"protein {pfc:.2f}")
            fig.add_vline(x=0, line_color=F.NEUTRAL)
            F.layout(fig, f"Peptide evidence for {name} ({s.de_info.get('A')} vs {s.de_info.get('B')}; red = p<0.05)",
                     "peptide log2 fold change ± 95% CI", "", legend=False, height=max(300, 34 * len(pd_) + 120))
            fig.update_yaxes(tickfont=dict(size=9, family="monospace"))
            figs["forest"] = F.fj(fig)
        if peps:
            order = list(M.columns)
            if gcol:
                order = sorted(order, key=lambda c: (str(s.meta.at[c, gcol]), c))
            Z = s.proc_pep.loc[peps, order]
            Z = Z.sub(Z.mean(axis=1), axis=0)
            Dm = s.proc_pep_detect.loc[peps, order]
            Z = Z.where(Dm)
            grp = s.meta.loc[order, gcol] if gcol else pd.Series("All", index=order)
            figs["pep_heat"] = F.fj(F.annotated_heatmap(Z, grp, s.colors, gcol or "", f"{name} – peptides across cells "
                                                        "(centred log2; blank = not detected)", list(Z.index),
                                                        cbar="centred log2", zmin=-3, zmax=3))
            Cm = s.proc_pep.loc[peps, order].T.corr().values if len(peps) > 1 else None
            if Cm is not None:
                figs["pep_corr"] = F.fj(F.heatmap(Cm, list(peps), list(peps), "Peptide–peptide correlation across cells",
                                                  scale="RdBu_r", zmin=-1, zmax=1, cbar="r", showx=False))
    return ok({"figs": figs, "posthoc": posthoc})


@app.post("/api/biomarker")
@one_at_a_time
def biomarker(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    level = b.get("level", "protein")
    M = s.proc if level == "protein" else s.proc_pep
    if M is None:
        raise HTTPException(400, "Peptide-level data not available.")
    gcol, ga, gb = b.get("group_col"), b.get("ga"), b.get("gb", "__rest__")
    A, B = _split(s, M, gcol, ga, gb)
    gbl = "rest" if gb in ("__rest__", None, "") else gb
    cols = A + B
    y = np.array([1] * len(A) + [0] * len(B))
    Xm = M[cols]
    Xm = Xm.T.fillna(Xm.min(axis=1) - 1).T  # undetected → below detection
    Xm = Xm.loc[Xm.var(axis=1) > 0]
    custom = [f for f in resolve(s, b.get("features") or [], level) if f in Xm.index]
    nfeat = int(b.get("n_features", 10))
    model = b.get("model", "logistic")
    folds = int(min(b.get("folds", 5), min(len(A), len(B))))
    repeats = int(b.get("repeats", 3))

    def make_model():
        if model == "rf":
            return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1, class_weight="balanced")
        if model == "svm":
            return make_pipeline(StandardScaler(), SVC(kernel="linear", probability=True, class_weight="balanced", random_state=0))
        if model == "lasso":
            return make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", solver="liblinear", C=0.5,
                                                                       class_weight="balanced", max_iter=2000))
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))

    V = Xm.values.T
    grid = np.linspace(0, 1, 101)
    tprs, aucs, sel = [], [], {}
    preds = np.zeros(len(y)); cnt = np.zeros(len(y))
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=42)
    for tr, te in cv.split(V, y):
        if custom:
            idx = [Xm.index.get_loc(f) for f in custom]
        else:  # feature selection inside the fold (no leakage)
            r = P.two_group_test(V[tr][y[tr] == 1].T, V[tr][y[tr] == 0].T, "welch", 2)
            score = np.nan_to_num(np.abs(r["t"]), nan=0)
            idx = np.argsort(-score)[:nfeat]
        for i in idx:
            sel[Xm.index[i]] = sel.get(Xm.index[i], 0) + 1
        clf = make_model().fit(V[tr][:, idx], y[tr])
        pr = clf.predict_proba(V[te][:, idx])[:, 1]
        preds[te] += pr; cnt[te] += 1
        if len(set(y[te])) == 2:
            fpr, tpr, _ = roc_curve(y[te], pr)
            tprs.append(np.interp(grid, fpr, tpr)); tprs[-1][0] = 0
            aucs.append(roc_auc_score(y[te], pr))
    nsplit = folds * repeats
    preds = preds / np.maximum(cnt, 1)
    mt, sdt = np.mean(tprs, 0), np.std(tprs, 0)
    mt[-1] = 1
    auc_m, auc_sd = float(np.mean(aucs)), float(np.std(aucs))
    figs = {}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[np.clip(mt + sdt, 0, 1), np.clip(mt - sdt, 0, 1)[::-1]],
                             fill="toself", fillcolor="rgba(0,114,178,0.18)", line=dict(width=0), name="± 1 SD",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=grid, y=mt, mode="lines", line=dict(color=F.PALETTE[0], width=3),
                             name=f"mean ROC (AUC = {auc_m:.3f} ± {auc_sd:.3f})"))
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color=F.NEUTRAL))
    F.layout(fig, f"Cross-validated ROC – {ga} vs {gbl} ({folds}-fold × {repeats})", "1 − specificity", "sensitivity")
    fig.update_layout(legend=dict(x=0.45, y=0.08))
    fig.update_xaxes(range=[0, 1], constrain="domain"); fig.update_yaxes(range=[0, 1.02], scaleanchor="x")
    figs["roc"] = F.fj(fig)
    yhat = (preds >= 0.5).astype(int)
    cmx = confusion_matrix(y, yhat, labels=[1, 0])
    figs["confusion"] = F.fj(F.heatmap(cmx, [f"pred {ga}", f"pred {gbl}"], [f"true {ga}", f"true {gbl}"],
                                       "Out-of-fold confusion matrix", scale="Blues", cbar="n", text=cmx))
    selfreq = pd.Series(sel).sort_values(ascending=False) / nsplit * 100
    selfreq = selfreq.head(max(nfeat, 15) if not custom else len(custom))
    figs["selection"] = F.fj(F.bar(flabel(s, selfreq.index, level), selfreq.values,
                                   "Feature selection stability across CV folds", "", "% of folds selected",
                                   horizontal=True, color=F.PALETTE[2]))
    # single-feature ROC for top 5 panel features
    top = list(selfreq.index[:5])
    fig = go.Figure()
    single = {}
    for i, f in enumerate(top):
        v = Xm.loc[f, cols].values
        a = roc_auc_score(y, v)
        sgn = 1 if a >= 0.5 else -1
        fpr, tpr, _ = roc_curve(y, sgn * v)
        single[f] = max(a, 1 - a)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{flabel(s, [f], level)[0]} ({single[f]:.2f})",
                                 line=dict(color=F.PALETTE[i % len(F.PALETTE)], width=2)))
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color=F.NEUTRAL))
    F.layout(fig, "Single-feature ROC (top panel features, apparent)", "1 − specificity", "sensitivity")
    fig.update_layout(legend=dict(x=0.45, y=0.05))
    figs["roc_single"] = F.fj(fig)
    # strip plots of top 6 features at single-cell resolution
    top6 = list(selfreq.index[:6])
    nr = int(np.ceil(len(top6) / 3)) or 1
    fig = make_subplots(rows=nr, cols=3, subplot_titles=flabel(s, top6, level), vertical_spacing=0.14)
    cm = {str(ga): F.colmap(s.colors, gcol, [str(ga)]).get(str(ga), F.PALETTE[3]), gbl: F.NEUTRAL}
    if gbl != "rest":
        cm[gbl] = F.colmap(s.colors, gcol, [gbl]).get(gbl, F.PALETTE[0])
    for i, f in enumerate(top6):
        for lab, cs in ((str(ga), A), (gbl, B)):
            fig.add_trace(go.Box(y=M.loc[f, cs], name=lab, marker_color=cm[lab], boxpoints="all", jitter=0.4,
                                 pointpos=0, marker=dict(size=3, opacity=0.7), showlegend=False, line=dict(width=1.3)),
                          row=i // 3 + 1, col=i % 3 + 1)
    F.layout(fig, "Top biomarkers at single-cell resolution", legend=False, height=330 * nr)
    fig.update_yaxes(title_text="log2 intensity" if level == "protein" else "log2 peptide intensity", col=1)
    figs["strips"] = F.fj(fig)
    # final model importance
    fidx = [Xm.index.get_loc(f) for f in (custom or list(selfreq.index[:nfeat]))]
    final = make_model().fit(V[:, fidx], y)
    est = final[-1] if hasattr(final, "steps") else final
    if hasattr(est, "coef_"):
        imp = est.coef_.ravel()
    else:
        imp = est.feature_importances_
    fnames = [Xm.index[i] for i in fidx]
    tbl = pd.DataFrame({"feature": fnames, "label": flabel(s, fnames, level),
                        "selection_pct": selfreq.reindex(fnames).fillna(0).values,
                        "weight_or_importance": imp,
                        "single_feature_AUROC": [single.get(f, np.nan) for f in fnames]})
    if s.de is not None and s.de_info.get("level") == level:
        dd = s.de.set_index("feature")
        for c in ("log2FC", "padj", "peptide_support"):
            if c in dd:
                tbl[c] = dd.reindex(fnames)[c].values
    tbl = tbl.sort_values("selection_pct", ascending=False)
    s.biomarker = tbl
    mname = {"logistic": "L2-regularised logistic regression", "lasso": "L1 (lasso) logistic regression",
             "rf": "random forest (300 trees)", "svm": "linear SVM"}[model]
    s.methods["9_biomarker"] = (f"A {level}-level biomarker panel discriminating {ga} from {gbl} was built with {mname} using "
                                f"{'a user-defined panel' if custom else f'the top {nfeat} features ranked by Welch t within each training fold'}"
                                f" and evaluated by {folds}-fold cross-validation repeated {repeats} times (mean AUC = {auc_m:.3f} ± {auc_sd:.3f}).")
    return ok({"figs": figs, "table": records(tbl), "auc": auc_m, "auc_sd": auc_sd,
               "accuracy": float((yhat == y).mean())})


# ----------------------------------------------------------------------------
# Multi-group tests, resolution scan, pseudotime, co-variation, style
# ----------------------------------------------------------------------------
@app.post("/api/de/multi")
@one_at_a_time
def de_multi(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    level = b.get("level", "protein")
    M = s.proc if level == "protein" else s.proc_pep
    if M is None:
        raise HTTPException(400, "Peptide-level data not available.")
    gcol = b.get("group_col")
    if gcol not in s.meta:
        raise HTTPException(400, "Choose a grouping column.")
    lab = s.meta.loc[M.columns, gcol].astype(str)
    keep = lab[(lab != "nan")].index
    lab = lab[keep]
    groups = sorted(lab.unique(), key=str)
    if len(groups) < 3:
        raise HTTPException(400, "Multi-group tests need at least 3 groups; use the two-group comparison instead.")
    method = b.get("method", "anova")
    stat, p, eff = P.multigroup_test(M[keep].values, lab.values, method, int(b.get("min_valid", 2)))
    padj = P.padjust(p, b.get("padj", "BH"))
    gm = pd.DataFrame({g: M.loc[:, keep][lab.index[lab == g]].mean(axis=1) for g in groups})
    df = pd.DataFrame({"feature": M.index, "label": flabel(s, M.index, level),
                       ("F" if method == "anova" else "H"): stat, "p": p, "padj": padj,
                       ("eta2" if method == "anova" else "epsilon2"): eff,
                       "max_log2FC": (gm.max(axis=1) - gm.min(axis=1)).values,
                       "top_group": gm.idxmax(axis=1).values})
    for g in groups:
        df[f"mean_{g}"] = gm[g].values
    df = df.sort_values("p", na_position="last")
    top = df.dropna(subset=["p"]).head(int(b.get("top_n", 30)))
    figs = {}
    Z = gm.loc[top["feature"]]
    Z = Z.sub(Z.mean(axis=1), axis=0).div(Z.std(axis=1).replace(0, 1), axis=0)
    if len(Z):
        o = leaves_order(Z.values)
        Z = Z.iloc[o]
        figs["heat"] = F.fj(F.heatmap(Z.values, groups, flabel(s, Z.index, level),
                                      f"Top {len(Z)} features by {'ANOVA' if method == 'anova' else 'Kruskal–Wallis'} (group means, z-score)",
                                      scale=F.DIVERGING, zmid=0, zmin=-2, zmax=2, cbar="z", xt=gcol,
                                      height=max(380, 16 * len(Z) + 140)))
    nlp = -np.log10(df["padj"].clip(lower=1e-300))
    fig = go.Figure(go.Scattergl(x=df["max_log2FC"], y=nlp, mode="markers", text=df["label"],
                                 marker=dict(size=6, color=np.where(df["padj"] <= 0.05, F.PALETTE[3], F.NEUTRAL), opacity=0.7),
                                 hovertemplate="%{text}<br>range %{x:.2f}<br>-log10 adj p %{y:.2f}<extra></extra>"))
    figs["overview"] = F.fj(F.layout(fig, "Effect range vs significance", "max − min group mean (log2)", "-log10 adj. p", legend=False))
    top6 = list(top["feature"][:6])
    if top6:
        nr = int(np.ceil(len(top6) / 3))
        fig = make_subplots(rows=nr, cols=3, subplot_titles=flabel(s, top6, level), vertical_spacing=0.15)
        cm = F.colmap(s.colors, gcol, groups)
        for i, f in enumerate(top6):
            for g in groups:
                fig.add_trace(go.Box(y=M.loc[f, lab.index[lab == g]], name=g, marker_color=cm[g], boxpoints="all",
                                     jitter=0.4, pointpos=0, marker=dict(size=3), showlegend=False, line=dict(width=1.2)),
                              row=i // 3 + 1, col=i % 3 + 1)
        F.layout(fig, "Top features across all groups", legend=False, height=320 * nr)
        fig.update_yaxes(title_text="log2 intensity", col=1)
        figs["boxes"] = F.fj(fig)
    s.methods["8b_multi"] = (f"Differences across all {len(groups)} {gcol} groups were tested with "
                             f"{'one-way ANOVA' if method == 'anova' else 'the Kruskal–Wallis test'} ({level} level), "
                             f"with {b.get('padj', 'BH')} correction; Tukey HSD was used for post-hoc comparisons.")
    s.multi = df
    return ok({"figs": figs, "table": records(df.head(3000)),
               "summary": {"n_tested": int(df["p"].notna().sum()), "n_sig": int((df["padj"] <= 0.05).sum()), "groups": len(groups)}})


def leaves_order(X):
    from scipy.cluster.hierarchy import leaves_list, linkage
    if X.shape[0] < 3:
        return list(range(X.shape[0]))
    return list(leaves_list(linkage(np.nan_to_num(X), "average", metric="euclidean")))


@app.post("/api/cluster/scan")
@one_at_a_time
def cluster_scan(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    from sklearn.metrics import silhouette_score
    pcs = _ensure_pcs(s, int(b.get("n_pcs", 15)))
    res = [0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5]
    ns, sil = [], []
    for r in res:
        lab = P.cluster(pcs, "louvain", resolution=r, n_neighbors=int(b.get("n_neighbors", 15)))
        ns.append(len(set(lab)))
        sil.append(float(silhouette_score(pcs, lab)) if len(set(lab)) > 1 else np.nan)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res, y=ns, mode="lines+markers", name="clusters", line=dict(color=F.PALETTE[0])))
    fig.add_trace(go.Scatter(x=res, y=sil, mode="lines+markers", name="silhouette", yaxis="y2", line=dict(color=F.PALETTE[1])))
    F.layout(fig, "Louvain resolution scan", "resolution", "# clusters",
             yaxis2=dict(overlaying="y", side="right", title="silhouette", showgrid=False))
    best = res[int(np.nanargmax(sil))] if np.isfinite(sil).any() else 1.0
    return ok({"figs": {"scan": F.fj(fig)}, "best": best})


@app.post("/api/pseudotime")
@one_at_a_time
def pseudotime(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    pcs = _ensure_pcs(s, int(b.get("n_pcs", 15)))
    if pcs.shape[0] > 6000:
        raise HTTPException(400, "Pseudotime is limited to 6,000 cells in this version.")
    gcol, root = b.get("group_col"), b.get("root")
    m = s.meta.loc[s.proc.columns]
    mask = (m[gcol].astype(str) == str(root)).values if gcol in m and root else np.zeros(len(m), bool)
    pt, dcs, ridx = P.diffusion_pseudotime(pcs, mask)
    meta = s.meta.copy()
    meta["Pseudotime"] = pd.Series(pt, index=s.proc.columns).reindex(meta.index)
    s.meta = meta
    if "Pseudotime" not in s.num_cols:
        s.num_cols.append("Pseudotime")
    figs = {}
    df = m.copy(); df["DC1"], df["DC2"], df["Pseudotime"] = dcs[:, 0], dcs[:, 1], pt
    fill = gcol if gcol in m else None
    figs["dc"] = F.fj(F.scatter_groups(df, "DC1", "DC2", fill, None, s.colors, "Diffusion map", "DC1", "DC2", size=7))
    figs["dc_pt"] = F.fj(F.scatter_continuous(df, "DC1", "DC2", "Pseudotime", "Diffusion pseudotime", "pseudotime",
                                              size=7, xt="DC1", yt="DC2"))
    if fill:
        figs["pt_box"] = F.fj(F.violin_groups(df, "Pseudotime", fill, s.colors, f"Pseudotime by {fill}", yt="pseudotime"))
    feats = resolve(s, b.get("features") or [], "protein")
    if not feats:
        r = np.array([stats.spearmanr(pt, s.proc.loc[f].values)[0] for f in s.proc.index])
        feats = list(s.proc.index[np.argsort(-np.abs(np.nan_to_num(r)))[:6]])
    order = np.argsort(pt)
    fig = go.Figure()
    for i, f in enumerate(feats[:8]):
        y = s.proc.loc[f].values[order]
        w = max(5, len(y) // 15)
        sm = pd.Series(y).rolling(w, center=True, min_periods=1).mean().values
        z = (sm - np.nanmean(sm)) / (np.nanstd(sm) or 1)
        fig.add_trace(go.Scatter(x=pt[order], y=z, mode="lines", name=flabel(s, [f])[0],
                                 line=dict(width=2.2, color=F.PALETTE[i % len(F.PALETTE)])))
    figs["trends"] = F.fj(F.layout(fig, "Protein trends along pseudotime (smoothed, z-score)", "pseudotime", "z-score"))
    s.methods["6b_pseudotime"] = (f"Diffusion pseudotime was computed on {pcs.shape[1]} PCs (Gaussian kernel on a kNN graph)"
                                  + (f" rooted in {gcol} = {root}." if root else "."))
    return ok({"figs": figs, **state_payload(s)})


@app.post("/api/covariation")
@one_at_a_time
def covariation(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    need(s, "proc")
    from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
    n = int(b.get("n", 80))
    L = s.proc
    top = L.var(axis=1).sort_values(ascending=False).index[:n]
    C = L.loc[top].T.corr(method=b.get("method", "pearson")).fillna(0)
    Z = linkage(1 - C.values[np.triu_indices(len(C), 1)], "average")
    order = leaves_list(Z)
    mods = fcluster(Z, t=int(b.get("k", 5)), criterion="maxclust")
    labs = flabel(s, C.index)
    Co = C.values[np.ix_(order, order)]
    lo = [labs[i] for i in order]
    figs = {"corr": F.fj(F.heatmap(Co, lo, lo, f"Protein co-variation across single cells (top {n} variable)",
                                   scale="RdBu_r", zmid=0, zmin=-1, zmax=1, cbar="r", showx=n <= 60, showy=n <= 100,
                                   height=max(480, min(900, 9 * n + 140))))}
    modser = pd.Series(mods, index=C.index)
    tbl = pd.DataFrame({"feature": C.index, "label": labs, "module": [f"M{m}" for m in mods]}).sort_values("module")
    gcol = b.get("group_col")
    if gcol in s.meta:
        lab = s.meta.loc[L.columns, gcol].astype(str)
        groups = sorted(lab[lab != "nan"].unique(), key=str)
        Zs = L.loc[top].sub(L.loc[top].mean(axis=1), axis=0).div(L.loc[top].std(axis=1).replace(0, 1), axis=0)
        sc = pd.DataFrame({f"M{k}": Zs.loc[modser.index[modser == k]].mean(axis=0) for k in sorted(set(mods))})
        gm = sc.groupby(lab.values).mean().reindex(groups)
        figs["modules"] = F.fj(F.heatmap(gm.T.values, groups, list(gm.columns), f"Module scores by {gcol}",
                                         scale=F.DIVERGING, zmid=0, cbar="mean z", xt=gcol, yt="module"))
    s.methods["7b_covar"] = (f"Protein co-variation was assessed by {b.get('method', 'pearson')} correlation of the {n} most variable "
                             f"proteins across cells, with average-linkage clustering into {b.get('k', 5)} modules.")
    return ok({"figs": figs, "table": records(tbl)})


PALETTES = {
    "okabe": F.PALETTE,
    "tableau": ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"],
    "set2": ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3"],
    "dark2": ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#666666"],
    "paired": ["#1F78B4", "#A6CEE3", "#33A02C", "#B2DF8A", "#E31A1C", "#FB9A99", "#FF7F00", "#FDBF6F", "#6A3D9A", "#CAB2D6", "#B15928", "#FFFF99"],
    "vivid": ["#E58606", "#5D69B1", "#52BCA3", "#99C945", "#CC61B0", "#24796C", "#DAA51B", "#2F8AC4", "#764E9F", "#ED645A", "#CC3A8E", "#A5AA99"],
}


@app.post("/api/style")
@one_at_a_time
def set_style(b: dict = Body(default={}), x_session: str = Header(None)):
    """Re-colour groups with a new palette, keeping colours the user picked by hand."""
    s = get_session(x_session)
    name = b.get("palette", "okabe")
    pal = PALETTES.get(name, F.PALETTE)
    pal = pal + [c for c in F.PALETTE if c not in pal]
    mapping = {}
    for col, mp in s.colors.items():
        if col == "Flag":
            continue
        i = 0
        for val in sorted(mp, key=str):
            if (col, val) in s.user_colors:
                continue
            new = pal[i % len(pal)]
            i += 1
            if mp[val] != new:
                mapping[mp[val]] = new
            mp[val] = new
    s.palette = name
    return ok({"colors": s.colors, "mapping": mapping})


# ----------------------------------------------------------------------------
# Clustome – transcriptome × proteome on shared genes
# ----------------------------------------------------------------------------
import os
import tempfile
from . import clustome as CM

CM_DIR = Path(tempfile.gettempdir()) / "flexicell_clustome"
CM_DIR.mkdir(exist_ok=True)


@app.post("/api/clustome/upload")
async def cm_upload(rna: UploadFile = File(None), rna_meta: UploadFile = File(None), prot: UploadFile = File(None),
                    prot_meta: UploadFile = File(None), genes: UploadFile = File(None), x_session: str = Header(None)):
    s = get_session(x_session)
    d = CM_DIR / "".join(ch for ch in x_session if ch.isalnum())[:40]
    d.mkdir(exist_ok=True)
    info = {}
    for key, f in (("rna", rna), ("rna_meta", rna_meta), ("prot", prot), ("prot_meta", prot_meta), ("genes", genes)):
        if f is None or not f.filename:
            continue
        path = d / key
        with open(path, "wb") as out:
            while True:
                chunk = await f.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        s.cm_files[key] = str(path)
        s.cm_files[key + "_name"] = f.filename
    for key in ("rna", "prot"):
        if key in s.cm_files:
            sn = CM.sniff(s.cm_files[key])
            info[key] = {"name": s.cm_files[key + "_name"], "columns": sn["columns"][:60], "n_columns": sn["n_columns"],
                         "first_values": sn["first_values"]}
    for key in ("rna_meta", "prot_meta"):
        if key in s.cm_files:
            mt = CM.read_meta(s.cm_files[key])
            info[key] = {"name": s.cm_files[key + "_name"], "columns": [str(c) for c in mt.columns], "n_rows": len(mt),
                         "preview": records(mt.head(5).astype(str))}
    if "genes" in s.cm_files:
        with open(s.cm_files["genes"], encoding="utf-8", errors="ignore") as fh:
            g = [CM.norm_gene(x) for x in re.split(r"[\s,;]+", fh.read()) if x.strip()]
        s.cm_genelist = sorted(set(g))
        info["genes"] = {"name": s.cm_files["genes_name"], "n": len(s.cm_genelist)}
    info["session_proteome"] = s.proc is not None
    info["session_groups"] = s.group_cols + (["Cluster"] if s.meta is not None and "Cluster" in s.meta else [])
    return ok(info)


_CM_DEMO = None


def _cm_demo_data():
    global _CM_DEMO
    if _CM_DEMO is None:
        from .demo import make_clustome_demo
        _CM_DEMO = make_clustome_demo()
    return _CM_DEMO


@app.post("/api/clustome/demo")
def cm_demo(x_session: str = Header(None)):
    """Load a matched demo: single-cell transcriptome (counts) + single-cell proteome on the same cell types."""
    s = get_session(x_session)
    rna, rmeta, prot, pmeta, glist = _cm_demo_data()
    d = CM_DIR / "".join(ch for ch in x_session if ch.isalnum())[:40]
    d.mkdir(exist_ok=True)
    rna.to_csv(d / "rna"); rmeta.to_csv(d / "rna_meta", index=False)
    prot.to_csv(d / "prot"); pmeta.to_csv(d / "prot_meta", index=False)
    (d / "genes").write_text("\n".join(glist))
    names = {"rna": "demo_scRNA_counts.csv", "rna_meta": "demo_scRNA_metadata.csv", "prot": "demo_SCP_intensities.csv",
             "prot_meta": "demo_SCP_metadata.csv", "genes": "demo_marker_genes.txt"}
    for k, v in names.items():
        s.cm_files[k] = str(d / k)
        s.cm_files[k + "_name"] = v
    s.cm_genelist = sorted({CM.norm_gene(g) for g in glist})
    out = {}
    for key in ("rna", "prot"):
        sn = CM.sniff(s.cm_files[key])
        out[key] = {"name": names[key], "columns": sn["columns"][:60], "n_columns": sn["n_columns"], "first_values": sn["first_values"]}
    for key, mt in (("rna_meta", rmeta), ("prot_meta", pmeta)):
        out[key] = {"name": names[key], "columns": list(mt.columns), "n_rows": len(mt), "preview": records(mt.head(5))}
    out["genes"] = {"name": names["genes"], "n": len(s.cm_genelist)}
    out["session_proteome"] = s.proc is not None
    out["session_groups"] = s.group_cols if s.meta is not None else []
    return ok(out)


@app.get("/api/clustome/demo/download")
def cm_demo_download():
    rna, rmeta, prot, pmeta, glist = _cm_demo_data()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("demo_scRNA_counts.csv", rna.to_csv())
        z.writestr("demo_scRNA_metadata.csv", rmeta.to_csv(index=False))
        z.writestr("demo_SCP_intensities.csv", prot.to_csv())
        z.writestr("demo_SCP_metadata.csv", pmeta.to_csv(index=False))
        z.writestr("demo_marker_genes.txt", "\n".join(glist))
        z.writestr("README.txt", "Matched demo for Clustome (FLEXI-Cell Analyst).\n"
                   "scRNA: 1,200 cells, raw counts, genes in rows; metadata column 'cell_type'.\n"
                   "SCP: 320 cells, linear intensities (blank = not detected), genes in rows; metadata column 'Cell_Type'.\n"
                   "Both contain Neuron, Astrocyte, Microglia and OPC cells and share 820 genes.\n")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": "attachment; filename=FLEXICell_Clustome_demo.zip"})


@app.post("/api/clustome/clear_genes")
def cm_clear_genes(x_session: str = Header(None)):
    s = get_session(x_session)
    s.cm_genelist = None
    s.cm_files.pop("genes", None)
    return ok({"ok": True})


@app.post("/api/clustome/clear")
def cm_clear(x_session: str = Header(None)):
    """Called on every page load: delete Clustome uploads (disk) and their processed data (memory)."""
    s = get_session(x_session)
    delete_cm_files(x_session)
    s.cm_files, s.cm_genelist, s.cm, s.cm_colors = {}, None, {}, {}
    for d in (s.methods, s.params):
        for k in [k for k in d if "clustome" in k.lower()]:
            d.pop(k, None)
    return ok({"ok": True})


def _cm_need(s: Session):
    if not s.cm or "rna" not in s.cm:
        raise HTTPException(400, "Match the transcriptome and proteome first (Clustome step 2).")
    return s.cm


@app.post("/api/clustome/match")
@one_at_a_time
def cm_match(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    f = s.cm_files
    if "rna" not in f or "rna_meta" not in f:
        raise HTTPException(400, "Upload the transcriptome CSV and its metadata.")
    # ---- proteome
    if b.get("prot_source") == "session":
        need(s, "proc")
        pm = s.meta.loc[s.proc.columns].copy()
        genes = [CM.norm_gene(g) for g in s.prot_ann.loc[s.proc.index, "Gene"]]
        PX = s.proc.copy()
        PX.index = genes
        PX = PX.groupby(level=0).mean()
        PX = PX[~PX.index.isin(["NAN", "", "NONE"])]
        prot_all = set(PX.index)
        prot_norm = "FLEXI-Cell processed log2"
        pmeta = pm
        pgcol = b.get("prot_group") if b.get("prot_group") in pm else None
    else:
        if "prot" not in f or "prot_meta" not in f:
            raise HTTPException(400, "Upload the proteome CSV and its metadata, or use the current FLEXI-Cell session.")
        pmeta = CM.read_meta(f["prot_meta"])
        pid = b.get("prot_meta_id") if b.get("prot_meta_id") in pmeta else pmeta.columns[0]
        pmeta[pid] = pmeta[pid].astype(str)
        pmeta = pmeta.drop_duplicates(pid).set_index(pid)
        porient = b.get("prot_orientation", "auto")
        if porient == "auto":
            porient = CM.guess_orientation(f["prot"], set(pmeta.index))
        PX, prot_all, _ = CM.read_matrix(f["prot"], porient, b.get("prot_id_col"), None, set(pmeta.index))
        PX, prot_norm = CM.normalise_prot(PX, b.get("prot_values", "auto"))
        PX = PX.loc[:, [c for c in PX.columns if c in pmeta.index]]
        prot_all = set(prot_all)
        pgcol = b.get("prot_group") if b.get("prot_group") in pmeta else None
    # ---- transcriptome
    rmeta = CM.read_meta(f["rna_meta"])
    rid = b.get("rna_meta_id") if b.get("rna_meta_id") in rmeta else rmeta.columns[0]
    rmeta[rid] = rmeta[rid].astype(str)
    rmeta = rmeta.drop_duplicates(rid).set_index(rid)
    rorient = b.get("rna_orientation", "auto")
    if rorient == "auto":
        rorient = CM.guess_orientation(f["rna"], set(rmeta.index))
    keep = set(PX.index)
    if b.get("gene_source") == "list" and s.cm_genelist:
        keep &= set(s.cm_genelist)
    RX, rna_all, lib = CM.read_matrix(f["rna"], rorient, b.get("rna_id_col"), keep, set(rmeta.index))
    if RX.shape[1] == 0:
        raise HTTPException(400, "No transcriptome cells matched the metadata IDs. Check the cell-ID column and orientation.")
    RX, rna_norm = CM.normalise_rna(RX, lib, b.get("rna_values", "auto"))
    RX = RX.loc[:, [c for c in RX.columns if c in rmeta.index]]
    common = sorted(set(RX.index) & set(PX.index))
    if b.get("gene_source") == "list" and s.cm_genelist:
        common = [g for g in common if g in set(s.cm_genelist)]
    if len(common) < 5:
        raise HTTPException(400, f"Only {len(common)} genes are shared. Check that both files use gene symbols "
                                 "(not Ensembl or UniProt IDs) and the gene/ID columns.")
    rgcol = b.get("rna_group") if b.get("rna_group") in rmeta else None
    mode = b.get("mode", "matched")
    if mode == "matched" and (not rgcol or not pgcol):
        raise HTTPException(400, "Matched-group mode needs a group column for both data sets (or switch to unmatched mode).")
    # subsample
    mx = int(b.get("max_cells", 3000))
    rcells = CM.subsample(rmeta.loc[RX.columns], rgcol, mx)
    pcells = CM.subsample(pmeta.loc[PX.columns], pgcol, mx)
    RX, PX = RX.loc[common, rcells], PX.loc[common, pcells]
    rlab = rmeta.loc[rcells, rgcol].astype(str).str.strip() if rgcol else pd.Series("All cells", index=rcells)
    plab = pmeta.loc[pcells, pgcol].astype(str).str.strip() if pgcol else pd.Series("All cells", index=pcells)
    common_groups, only_r, only_p = [], [], []
    if mode == "matched":
        rk = {g.lower(): g for g in rlab.unique()}
        pk = {g.lower(): g for g in plab.unique()}
        shared = sorted(set(rk) & set(pk))
        if not shared:
            raise HTTPException(400, "No group names match between the two data sets. Rename the groups or use unmatched mode.")
        rlab = rlab.map(lambda g: pk.get(g.lower(), g))
        common_groups = [pk[k] for k in shared]
        only_r = sorted(set(rlab.unique()) - set(common_groups))
        only_p = sorted(set(plab.unique()) - set(common_groups))
    s.cm = {"rna": RX, "prot": PX, "rlab": rlab, "plab": plab, "mode": mode, "common": common,
            "common_groups": common_groups, "rna_group": rgcol, "prot_group": pgcol,
            "rna_norm": rna_norm, "prot_norm": prot_norm, "rna_all": set(rna_all), "prot_all": prot_all,
            "rdet": RX > 0, "pdet": PX.notna()}
    s.cm_colors = {}
    CM.colors_for(s.cm_colors, common_groups + only_r + only_p)
    sets = {"Transcriptome": set(rna_all), "Proteome": prot_all}
    if s.cm_genelist and b.get("gene_source") == "list":
        sets["Gene list"] = set(s.cm_genelist)
    figs = {"venn": F.fj(CM.venn(sets, "Gene overlap"))}
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Transcriptome cells", "Proteome cells"), horizontal_spacing=0.08)
    for j, lab in enumerate((rlab, plab)):
        vc = lab.value_counts().sort_index()
        fig.add_trace(go.Bar(x=vc.index, y=vc.values, marker_color=[s.cm_colors.get(g, F.NEUTRAL) for g in vc.index],
                             text=vc.values, textposition="outside", showlegend=False), row=1, col=j + 1)
    figs["cells"] = F.fj(F.layout(fig, "Cells per group (after subsampling)", legend=False, height=360))
    expr_r = s.cm["rdet"].mean(axis=1) * 100
    expr_p = s.cm["pdet"].mean(axis=1) * 100
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=expr_r, name="Transcriptome", opacity=0.6, marker_color=F.PALETTE[0], nbinsx=40))
    fig.add_trace(go.Histogram(x=expr_p, name="Proteome", opacity=0.6, marker_color=F.PALETTE[3], nbinsx=40))
    fig.update_layout(barmode="overlay")
    figs["detect"] = F.fj(F.layout(fig, "Detection rate of shared genes", "% cells with signal", "# genes"))
    s.methods["10_clustome"] = (f"Clustome compared {RX.shape[1]} transcriptome cells ({rna_norm}) with {PX.shape[1]} proteome cells "
                                f"({prot_norm}) on {len(common)} shared genes"
                                + (f" from a user-supplied list of {len(s.cm_genelist)}" if b.get('gene_source') == 'list' and s.cm_genelist else "")
                                + (f", with {len(common_groups)} matched groups." if mode == "matched" else " in unmatched-group mode."))
    return ok({"figs": figs, "summary": {
        "rna_genes": len(rna_all), "prot_genes": len(prot_all), "common": len(common), "rna_cells": RX.shape[1],
        "prot_cells": PX.shape[1], "common_groups": common_groups, "only_rna": only_r, "only_prot": only_p,
        "rna_norm": rna_norm, "prot_norm": prot_norm, "rna_orientation": rorient, "mode": mode,
        "rna_groups": sorted(rlab.unique(), key=str), "prot_groups": sorted(plab.unique(), key=str)}, "genes": common[:5000]})


@app.post("/api/clustome/run")
@one_at_a_time
def cm_run(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    c = _cm_need(s)
    npc, nn, md, res = int(b.get("n_pcs", 20)), int(b.get("n_neighbors", 15)), float(b.get("min_dist", 0.3)), float(b.get("resolution", 0.8))
    ZR, ZP = CM.zscore_fill(c["rna"]), CM.zscore_fill(c["prot"])
    genes = sorted(set(ZR.index) & set(ZP.index))
    ZR, ZP = ZR.loc[genes], ZP.loc[genes]
    coR, clR, _ = CM.embed_mod(ZR, npc, nn, md, res)
    coP, clP, _ = CM.embed_mod(ZP, npc, nn, md, res)
    coP = CM.standardise(coP)
    coR = CM.standardise(coR)
    rl, pl = c["rlab"].values, c["plab"].values
    aligned = False
    if b.get("align", True) and c["mode"] == "matched" and len(c["common_groups"]) >= 2:
        coR = CM.procrustes_to(coR, rl, coP, pl, c["common_groups"])
        aligned = True
    clR = np.array(["R" + x[1:] if x.startswith("C") else x for x in clR], dtype=object)
    clP = np.array(["P" + x[1:] if x.startswith("C") else x for x in clP], dtype=object)
    c.update({"ZR": ZR, "ZP": ZP, "coR": coR, "coP": coP, "clR": pd.Series(clR, index=ZR.columns),
              "clP": pd.Series(clP, index=ZP.columns), "genes": genes, "aligned": aligned})
    CM.colors_for(s.cm_colors, sorted(set(clR), key=lambda x: (len(x), x)) + sorted(set(clP), key=lambda x: (len(x), x)))
    s.params["clustome"] = b
    return ok(_cm_views(s, b))


def _cm_views(s: Session, b: dict):
    c = s.cm
    colour = b.get("color_by", "group")
    rng = CM.shared_range(c["coR"], c["coP"])
    size, alpha = float(b.get("size", 6)), float(b.get("alpha", 0.85))
    hl = [b["highlight"]] if b.get("highlight") else None
    figs = {}
    if colour == "cluster":
        lr, lp = c["clR"].values, c["clP"].values
    else:
        lr, lp = c["rlab"].values, c["plab"].values
    tag = "groups" if colour != "cluster" else "unsupervised clusters"
    figs["umap_rna"] = F.fj(CM.umap_fig(c["coR"], lr, c["ZR"].columns, s.cm_colors, f"Transcriptome – {tag}", rng, size, alpha, hl))
    figs["umap_prot"] = F.fj(CM.umap_fig(c["coP"], lp, c["ZP"].columns, s.cm_colors, f"Proteome – {tag}", rng, size, alpha, hl))
    # cross-modality similarity
    GR = CM.group_means(c["ZR"], c["rlab"])
    GP = CM.group_means(c["ZP"], c["plab"])
    C, pairs = CM.similarity(GR, GP)
    fig = F.heatmap(C, list(GP.columns), list(GR.columns), "Group similarity (Spearman ρ)",
                    scale=F.DIVERGING, zmid=0, zmin=-1, zmax=1, cbar="ρ", xt="Proteome groups", yt="Transcriptome groups",
                    text=np.round(C, 2))
    for i, j in pairs:
        fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5, line=dict(color="#111", width=2.5))
    fig.data[0].meta = "div"
    figs["sim_groups"] = F.fj(fig)
    CR = CM.group_means(c["ZR"], c["clR"], sorted(c["clR"].unique(), key=lambda x: (len(x), x)))
    CP = CM.group_means(c["ZP"], c["clP"], sorted(c["clP"].unique(), key=lambda x: (len(x), x)))
    C2, pairs2 = CM.similarity(CR, CP)
    fig = F.heatmap(C2, list(CP.columns), list(CR.columns), "Unsupervised cluster matching (Spearman)",
                    scale=F.DIVERGING, zmid=0, zmin=-1, zmax=1, cbar="ρ", xt="Proteome clusters", yt="Transcriptome clusters",
                    text=np.round(C2, 2))
    for i, j in pairs2:
        fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5, line=dict(color="#111", width=2.5))
    fig.data[0].meta = "div"
    figs["sim_clusters"] = F.fj(fig)
    # composition: clusters vs groups per modality
    for key, cl, lab, name in (("comp_rna", c["clR"], c["rlab"], "Transcriptome"), ("comp_prot", c["clP"], c["plab"], "Proteome")):
        ct = pd.crosstab(cl, lab)
        ct = ct.reindex(sorted(ct.index, key=lambda x: (len(x), x)))
        frac = ct.div(ct.sum(axis=1), axis=0) * 100
        figs[key] = F.fj(F.heatmap(frac.values, list(ct.columns), list(ct.index), f"{name}: cluster composition (%)",
                                   scale="Blues", zmin=0, zmax=100, cbar="%", text=ct.values))
    matches = [{"transcriptome": GR.columns[i], "proteome": GP.columns[j], "rho": float(C[i, j])} for i, j in pairs]
    return {"figs": figs, "aligned": c["aligned"], "matches": matches,
            "n_genes": len(c["genes"]), "clusters": {"rna": int(c["clR"].nunique()), "prot": int(c["clP"].nunique())}}


@app.post("/api/clustome/view")
@one_at_a_time
def cm_view(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    c = _cm_need(s)
    if "coR" not in c:
        raise HTTPException(400, "Run the Clustome analysis first.")
    return ok(_cm_views(s, b))


@app.post("/api/clustome/heatmap")
@one_at_a_time
def cm_heatmap(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    c = _cm_need(s)
    if "ZR" not in c:
        raise HTTPException(400, "Run the Clustome analysis first.")
    n = int(b.get("n", 30))
    sup = b.get("mode", "supervised") == "supervised"
    level = b.get("level", "group")
    ZR, ZP = c["ZR"], c["ZP"]
    if sup:
        labR, labP = c["rlab"], c["plab"]
        if c["mode"] == "matched":
            groups = c["common_groups"]
            tR, tP = CM.ovr_t(ZR, labR, groups), CM.ovr_t(ZP, labP, groups)
            per = max(1, math.ceil(n / max(1, len(groups))))
            chosen, owner = [], {}
            for g in groups:
                if g not in tR or g not in tP:
                    continue
                score = (tR[g].rank(pct=True) + tP[g].rank(pct=True)) / 2
                for gene in score.sort_values(ascending=False).index:
                    if gene not in owner:
                        owner[gene] = g; chosen.append(gene)
                        if sum(1 for v in owner.values() if v == g) >= per:
                            break
            genes = chosen[:n]
            colR = colP = groups
            title = f"Supervised: top {len(genes)} consensus markers per matched group"
        else:
            gR, gP = sorted(labR.unique(), key=str), sorted(labP.unique(), key=str)
            tR, tP = CM.ovr_t(ZR, labR, gR), CM.ovr_t(ZP, labP, gP)
            per = max(1, math.ceil(n / max(1, len(gR) + len(gP))))
            chosen = []
            for t in list(tR.values()) + list(tP.values()):
                for gene in t.sort_values(ascending=False).index[:per]:
                    if gene not in chosen:
                        chosen.append(gene)
            genes = chosen[:n]
            colR, colP = gR, gP
            title = f"Supervised: top {len(genes)} markers of each modality's own groups"
    else:
        labR, labP = c["clR"], c["clP"]
        vr = c["rna"].loc[c["genes"]].var(axis=1).rank(pct=True)
        vp = c["prot"].loc[c["genes"]].var(axis=1).rank(pct=True)
        genes = list(((vr + vp) / 2).sort_values(ascending=False).index[:n])
        colR = sorted(labR.unique(), key=lambda x: (len(x), x))
        colP = sorted(labP.unique(), key=lambda x: (len(x), x))
        title = f"Unsupervised: {len(genes)} most variable shared genes × Louvain clusters"
    if not genes:
        raise HTTPException(400, "No marker genes found for these groups.")
    GR = CM.group_means(ZR.loc[genes], labR, colR)
    GP = CM.group_means(ZP.loc[genes], labP, colP)
    zz = lambda G: G.sub(G.mean(axis=1), axis=0).div(G.std(axis=1).replace(0, 1), axis=0).fillna(0)
    GRz, GPz = zz(GR), zz(GP)
    if b.get("cluster_genes", not sup) and len(genes) > 2:
        genes = [genes[i] for i in leaves_order(np.hstack([GRz.values, GPz.values]))]
    if not sup:
        colR = [colR[i] for i in leaves_order(GRz.T.values)] if len(colR) > 2 else colR
        colP = [colP[i] for i in leaves_order(GPz.T.values)] if len(colP) > 2 else colP
    figs = {}
    if level == "cells":
        def cell_cols(Z, lab, cols, k=600):
            idx = [i for g in cols for i in lab.index[lab.astype(str) == g]]
            if len(idx) > k:
                idx = [idx[i] for i in np.linspace(0, len(idx) - 1, k).astype(int)]
            return idx
        cr, cp = cell_cols(ZR, labR, colR), cell_cols(ZP, labP, colP)
        figs["heat"] = F.fj(CM.side_heatmap(ZR, ZP, genes, cr, cp, title + " (single cells)", s.cm_colors,
                                            list(labR.loc[cr].astype(str)), list(labP.loc[cp].astype(str))))
    else:
        figs["heat"] = F.fj(CM.side_heatmap(GRz, GPz, genes, colR, colP, title + " (group means)"))
    dg = genes[: min(len(genes), int(b.get("dot_n", 25)))]
    figs["dots"] = F.fj(CM.side_dotplot(dg, colR, colP, ZR, ZP, c["rdet"], c["pdet"], labR, labP,
                                        "Dot plot: % cells expressing (size) and mean z (colour)"))
    tbl = pd.DataFrame({"gene": genes})
    if sup and c["mode"] == "matched":
        tbl["group"] = [owner.get(g, "") for g in genes]
    return ok({"figs": figs, "genes": genes, "table": records(tbl)})


@app.post("/api/clustome/gene")
@one_at_a_time
def cm_gene(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    c = _cm_need(s)
    if "ZR" not in c:
        raise HTTPException(400, "Run the Clustome analysis first.")
    want = [CM.norm_gene(g) for g in (b.get("genes") or []) if str(g).strip()]
    genes = [g for g in want if g in c["genes"]]
    missing = [g for g in want if g not in c["genes"]]
    if not genes:
        raise HTTPException(400, "None of these genes are in the shared gene set.")
    rng = CM.shared_range(c["coR"], c["coP"])
    size = float(b.get("size", 6))
    figs = {}
    ZR, ZP = c["ZR"], c["ZP"]
    if len(genes) == 1:
        g = genes[0]
        vr, vp = c["rna"].loc[g, ZR.columns].values, c["prot"].loc[g, ZP.columns].values
        figs["feat_rna"] = F.fj(CM.umap_fig(c["coR"], None, ZR.columns, None, f"{g} – transcriptome", rng, size, values=vr, cbar="log expr"))
        figs["feat_prot"] = F.fj(CM.umap_fig(c["coP"], None, ZP.columns, None, f"{g} – proteome", rng, size, values=vp, cbar="log2"))
        name = g
    else:
        vr = ZR.loc[genes].mean(axis=0).values
        vp = ZP.loc[genes].mean(axis=0).values
        name = f"module of {len(genes)} genes"
        figs["feat_rna"] = F.fj(CM.umap_fig(c["coR"], None, ZR.columns, None, f"Module score – transcriptome", rng, size, values=vr, cbar="mean z"))
        figs["feat_prot"] = F.fj(CM.umap_fig(c["coP"], None, ZP.columns, None, f"Module score – proteome", rng, size, values=vp, cbar="mean z"))
    # violins per group, both modalities
    fig = make_subplots(rows=1, cols=2, subplot_titles=(MODN := ("Transcriptome", "Proteome")), horizontal_spacing=0.08)
    for j, (vals, lab) in enumerate(((vr, c["rlab"]), (vp, c["plab"]))):
        for grp in sorted(lab.unique(), key=str):
            m = (lab.astype(str) == grp).values
            v = vals[m]
            v = v[np.isfinite(v)]
            col = s.cm_colors.get(grp, F.NEUTRAL)
            fig.add_trace(go.Violin(y=v, x=[grp] * len(v), name=grp, line_color=col, fillcolor=col, opacity=0.55, box_visible=True,
                                    points="all", pointpos=0, jitter=0.35, marker=dict(size=2.5, color=col), showlegend=False,
                                    spanmode="hard", width=0.8), row=1, col=j + 1)
    F.layout(fig, f"{name} by group", legend=False, height=400)
    if len(genes) == 1:
        fig.update_yaxes(title_text="log expression", row=1, col=1)
        fig.update_yaxes(title_text="log2 intensity", row=1, col=2)
    else:
        fig.update_yaxes(title_text="module score (mean z)")
    figs["violins"] = F.fj(fig)
    # small multiples for up to 6 genes
    if len(genes) > 1:
        gg = genes[:6]
        fig = make_subplots(rows=2, cols=len(gg), subplot_titles=[f"{g} · RNA" for g in gg] + [f"{g} · protein" for g in gg],
                            horizontal_spacing=0.02, vertical_spacing=0.08)
        for j, g in enumerate(gg):
            for i, (co, M, cells) in enumerate(((c["coR"], c["rna"], ZR.columns), (c["coP"], c["prot"], ZP.columns))):
                v = M.loc[g, cells].values.astype(float)
                fin = np.isfinite(v)
                vz = np.full_like(v, np.nan)
                if fin.any():
                    vz[fin] = (v[fin] - np.nanmean(v)) / (np.nanstd(v) or 1)
                o = np.argsort(np.nan_to_num(vz, nan=-9))
                fig.add_trace(go.Scattergl(x=co[o, 0], y=co[o, 1], mode="markers",
                                           marker=dict(size=3.5, color=vz[o], colorscale=F.SEQ, cmin=-2, cmax=2.5,
                                                       showscale=(i == 0 and j == len(gg) - 1),
                                                       colorbar=dict(title=dict(text="z", side="right"), thickness=10)),
                                           hoverinfo="skip", showlegend=False, meta="seq"), row=i + 1, col=j + 1)
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        figs["multiples"] = F.fj(F.layout(fig, "Shared markers side by side (top row transcriptome, bottom row proteome)",
                                          legend=False, height=520))
    # group-level RNA vs protein scatter for the gene(s)
    if c["mode"] == "matched" and len(c["common_groups"]) >= 2:
        fig = go.Figure()
        for k, g in enumerate(genes[:8]):
            xr = [np.nanmean(c["rna"].loc[g, c["rlab"].index[c["rlab"] == grp]]) for grp in c["common_groups"]]
            yp = [np.nanmean(c["prot"].loc[g, c["plab"].index[c["plab"] == grp]]) for grp in c["common_groups"]]
            fig.add_trace(go.Scatter(x=xr, y=yp, mode="markers+lines+text" if len(genes) == 1 else "markers+lines",
                                     text=c["common_groups"], textposition="top center", name=g,
                                     marker=dict(size=10, color=F.PALETTE[k % len(F.PALETTE)])))
        figs["pairs"] = F.fj(F.layout(fig, "Group means: transcript vs protein", "mean RNA (log)", "mean protein (log2)"))
    dg = genes[:30]
    labs = (c["rlab"], c["plab"])
    gR = sorted(labs[0].unique(), key=str); gP = sorted(labs[1].unique(), key=str)
    figs["dots"] = F.fj(CM.side_dotplot(dg, gR, gP, ZR, ZP, c["rdet"], c["pdet"], labs[0], labs[1], "Selected genes: dot plot"))
    return ok({"figs": figs, "missing": missing, "genes": genes})


@app.post("/api/clustome/concordance")
@one_at_a_time
def cm_concord(b: dict = Body(default={}), x_session: str = Header(None)):
    s = get_session(x_session)
    c = _cm_need(s)
    if "ZR" not in c:
        raise HTTPException(400, "Run the Clustome analysis first.")
    figs = {}
    genes = c["genes"]
    mr = c["rna"].loc[genes].mean(axis=1)
    mp = c["prot"].loc[genes].mean(axis=1)
    rho = stats.spearmanr(mr, mp, nan_policy="omit")[0]
    fig = go.Figure(go.Scattergl(x=mr, y=mp, mode="markers", text=genes, marker=dict(size=5, color=F.PALETTE[0], opacity=0.6),
                                 hovertemplate="%{text}<br>RNA %{x:.2f}<br>protein %{y:.2f}<extra></extra>"))
    figs["global"] = F.fj(F.layout(fig, f"Mean transcript vs mean protein (ρ = {rho:.2f})",
                                   "mean RNA (log)", "mean protein (log2)", legend=False))
    tbl = pd.DataFrame({"gene": genes, "mean_rna": mr.values, "mean_protein": mp.values})
    summ = {"global_rho": float(rho)}
    if c["mode"] == "matched" and len(c["common_groups"]) >= 3:
        groups = c["common_groups"]
        GR = pd.DataFrame({g: c["rna"].loc[genes, c["rlab"].index[c["rlab"] == g]].mean(axis=1) for g in groups})
        GP = pd.DataFrame({g: c["prot"].loc[genes, c["plab"].index[c["plab"] == g]].mean(axis=1) for g in groups})
        r = np.array([np.corrcoef(GR.loc[g], GP.loc[g])[0, 1] if GR.loc[g].std() > 0 and GP.loc[g].std() > 0 else np.nan for g in genes])
        tbl["group_corr"] = r
        fig = go.Figure(go.Histogram(x=r[np.isfinite(r)], nbinsx=30, marker_color=F.PALETTE[2]))
        fig.add_vline(x=float(np.nanmedian(r)), line_dash="dash", line_color=F.NEUTRAL, annotation_text=f"median {np.nanmedian(r):.2f}")
        figs["gene_corr"] = F.fj(F.layout(fig, f"Per-gene RNA–protein r ({len(groups)} groups)",
                                          "Pearson r (group means)", "# genes", legend=False))
        summ["median_gene_r"] = float(np.nanmedian(r))
        order = np.argsort(np.nan_to_num(r, nan=0))
        sel = [genes[i] for i in list(order[:10]) + list(order[-10:]) if np.isfinite(r[i])]
        if sel:
            zz = lambda G: G.sub(G.mean(axis=1), axis=0).div(G.std(axis=1).replace(0, 1), axis=0)
            figs["extremes"] = F.fj(CM.side_heatmap(zz(GR.loc[sel]), zz(GP.loc[sel]), sel, groups, groups,
                                                    "Most discordant (top) and most concordant (bottom) genes"))
    if c["mode"] == "matched" and c["common_groups"]:
        grp = b.get("group") if b.get("group") in c["common_groups"] else c["common_groups"][0]
        out = {}
        for key, M, lab in (("rna", c["rna"], c["rlab"]), ("prot", c["prot"], c["plab"])):
            A = M.loc[genes, lab.index[lab == grp]].values
            B = M.loc[genes, lab.index[(lab != grp) & lab.isin(c["common_groups"])]].values
            out[key] = P.two_group_test(A, B, "welch", 2)
        fr, fp = out["rna"]["log2FC"], out["prot"]["log2FC"]
        sr, sp = out["rna"]["padj"] <= 0.05, out["prot"]["padj"] <= 0.05
        cat = np.where(sr & sp & (np.sign(fr) == np.sign(fp)), "concordant (both significant)",
                       np.where(sr & sp, "opposite direction", np.where(sr, "RNA only", np.where(sp, "protein only", "n.s."))))
        cols = {"concordant (both significant)": F.PALETTE[2], "opposite direction": F.PALETTE[4], "RNA only": F.PALETTE[0],
                "protein only": F.PALETTE[3], "n.s.": F.NEUTRAL}
        fig = go.Figure()
        for k, col in cols.items():
            m = cat == k
            fig.add_trace(go.Scattergl(x=fr[m], y=fp[m], mode="markers", name=f"{k} ({m.sum()})", text=np.array(genes)[m],
                                       marker=dict(size=6, color=col, opacity=0.8 if k != "n.s." else 0.35),
                                       hovertemplate="%{text}<br>RNA %{x:.2f}<br>protein %{y:.2f}<extra></extra>"))
        both = np.isfinite(fr) & np.isfinite(fp)
        rr = stats.spearmanr(fr[both], fp[both])[0] if both.sum() > 3 else np.nan
        top = np.argsort(-(np.nan_to_num(np.abs(fr)) + np.nan_to_num(np.abs(fp))))[:12]
        for i in top:
            if cat[i] != "n.s.":
                fig.add_annotation(x=fr[i], y=fp[i], text=genes[i], showarrow=False, yshift=9, font=dict(size=9))
        fig.add_hline(y=0, line_color=F.NEUTRAL); fig.add_vline(x=0, line_color=F.NEUTRAL)
        F.layout(fig, f"{grp} vs rest: fold change (ρ = {rr:.2f})", "RNA log fold change", "protein log2 fold change", height=520)
        fig.update_layout(legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top", bgcolor="rgba(128,128,128,0.08)", font=dict(size=10)))
        figs["fc"] = F.fj(fig)
        tbl[f"rna_FC_{grp}"] = fr; tbl[f"protein_FC_{grp}"] = fp; tbl[f"class_{grp}"] = cat
        summ["fc_rho"] = float(rr) if np.isfinite(rr) else None
        summ["group"] = grp
    return ok({"figs": figs, "table": records(tbl.sort_values(tbl.columns[-1] if len(tbl.columns) > 3 else "gene")), "summary": summ})


@app.get("/api/clustome/export")
def cm_export(sid: str):
    s = get_session(sid)
    c = _cm_need(s)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("shared_genes.txt", "\n".join(c["common"]))
        if "coR" in c:
            z.writestr("transcriptome_umap.csv", pd.DataFrame(c["coR"], index=c["ZR"].columns, columns=["UMAP1", "UMAP2"])
                       .assign(group=c["rlab"].values, cluster=c["clR"].values).to_csv())
            z.writestr("proteome_umap.csv", pd.DataFrame(c["coP"], index=c["ZP"].columns, columns=["UMAP1", "UMAP2"])
                       .assign(group=c["plab"].values, cluster=c["clP"].values).to_csv())
        z.writestr("methods.txt", s.methods.get("10_clustome", ""))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": "attachment; filename=FLEXICell_Clustome.zip"})


@app.post("/api/report")
@one_at_a_time
def pdf_report(b: dict = Body(default={}), x_session: str = Header(None)):
    from .report import build_report, safe_filename
    s = get_session(x_session)
    user = (b.get("user") or "").strip()
    if not user:
        raise HTTPException(400, "Please enter your name for the report.")
    rdate = (b.get("date") or datetime.now().strftime("%Y-%m-%d")).strip()
    figs = b.get("figures") or []
    if len(figs) > 120:
        figs = figs[:120]
    pdf = build_report(s, user[:80], rdate, (b.get("project") or "").strip()[:150], (b.get("notes") or "").strip()[:3000],
                       figs, APP_VERSION, STATIC / "logo.png")
    fn = safe_filename(user, rdate)
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{fn}"',
                                                                "X-Filename": fn})


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
def _mkey(k):
    from .report import method_key
    return method_key(k)


@app.get("/api/methods")
def methods(x_session: str = Header(None)):
    s = get_session(x_session)
    txt = " ".join(v for k, v in sorted(s.methods.items(), key=lambda kv: _mkey(kv[0])))
    return ok({"text": txt, "params": s.params})


@app.get("/api/export")
def export(sid: str):
    s = get_session(sid)
    need(s)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name, df, index=True):
            z.writestr(name, df.to_csv(index=index))
        meta = s.meta.copy()
        meta["Status"] = ["removed: " + s.removed[i] if i in s.removed else "active" for i in meta.index]
        put("metadata_annotated.csv", meta)
        put("protein_raw_matrix.csv", s.prot_raw.join(s.prot_ann))
        if s.qc is not None:
            put("qc_per_sample.csv", s.qc)
        if s.proc is not None:
            put("protein_processed_log2.csv", s.proc.join(s.prot_ann))
            put("protein_detection_mask.csv", s.proc_detect.astype(int))
        if s.proc_pep is not None:
            put("peptide_processed_log2.csv", s.proc_pep.join(s.pep_ann.drop(columns="Peptide")))
        for k, E in s.emb.items():
            put(f"embedding_{k}.csv", E.join(s.meta[["Label"]]))
        if s.markers is not None:
            put("markers_one_vs_rest.csv", s.markers, False)
        if s.de is not None:
            put(f"differential_{s.de_info.get('A')}_vs_{s.de_info.get('B')}.csv", s.de, False)
        if s.de_pep is not None:
            put("differential_peptide_level.csv", s.de_pep, False)
        if s.biomarker is not None:
            put("biomarker_panel.csv", s.biomarker, False)
        txt = " ".join(v for k, v in sorted(s.methods.items(), key=lambda kv: _mkey(kv[0])))
        z.writestr("methods.txt", f"FLEXI-Cell Analyst v{APP_VERSION} – generated {datetime.now():%Y-%m-%d %H:%M}\n\n{txt}\n")
        z.writestr("parameters.json", json.dumps(clean(s.params), indent=2))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": "attachment; filename=FLEXICell_Analyst_results.zip"})


@app.get("/api/health")
def health():
    purge_expired()
    return {"status": "ok", "version": APP_VERSION}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
