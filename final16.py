# -*- coding: utf-8 -*-
"""
ClustOme — Dual-Dataset Edition (Genes + Proteins)
+ Four Interactive Plots per Dataset (independent controls & export)
+ Plot type dropdown (Scatter/Biplot/Loadings/Scree/VIP by algorithm)
+ Component pair dropdown (1 vs 2, 1 vs 3, 2 vs 3, …)
+ Controls at the bottom (scrollable), plots scrollable
"""

# ---- Safe Qt flags (Wayland/Crostini) ----
import os, sys, traceback, tempfile, time
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("QTWEBENGINE_DISABLE_GPU", "1")
os.environ.setdefault("QT_OPENGL", "software")
flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
flags = flags.replace("--disable-software-rasterizer", "")
for f in ["--disable-gpu", "--disable-gpu-compositing", "--use-gl=swiftshader"]:
    if f not in flags: flags += " " + f
os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = flags.strip()
# ------------------------------------------

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QUrl, QCoreApplication
from PyQt5.QtGui import QFont, QPixmap, QCursor, QDesktopServices
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QFileDialog, QFrame, QLineEdit, QTextEdit, QCheckBox,
    QTabWidget, QComboBox, QSpinBox, QDoubleSpinBox, QMessageBox, QProgressBar,
    QScrollArea
)
from PyQt5.QtWebEngineWidgets import QWebEngineView, QWebEngineSettings

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cross_decomposition import PLSRegression
from sklearn.cluster import KMeans, DBSCAN

# Optional UMAP
try:
    from umap import UMAP
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import sequential, qualitative, diverging
from scipy.spatial import ConvexHull

# ======= Header/Footer images (optional) =======
IMAGE_WORDMARK = "logo.png"
IMAGE_LOGO     = "footer1.png"
IMAGE_FOOTER_LEFT   = "footer2.png"
IMAGE_FOOTER_CENTER = "footer3.png"
GITHUB_URL = "https://github.com/your-org/your-repo"
TUTORIAL_URL = "https://your-site.example.com/tutorial"
CORRESPONDENCE_TEXT = "Correspondence: your.name@institute.edu"
CORRESPONDENCE_URL = "mailto:your.name@institute.edu"
# ===============================================

# ----------------------------
# Utilities
# ----------------------------
def prepare_webview(view: QWebEngineView):
    s = view.settings()
    s.setAttribute(QWebEngineSettings.JavascriptEnabled, True)
    s.setAttribute(QWebEngineSettings.PluginsEnabled, True)

def show_plot_in_webview(view: QWebEngineView, fig_or_html):
    if isinstance(fig_or_html, go.Figure):
        html = pio.to_html(fig_or_html, full_html=True, include_plotlyjs="inline")
    else:
        html = fig_or_html
    fd, path = tempfile.mkstemp(suffix=".html")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(html)
    QTimer.singleShot(0, lambda: view.setUrl(QUrl.fromLocalFile(path)))

def _scale_pixmap(path: str, target_h: int) -> Optional[QPixmap]:
    if not path: return None
    pm = QPixmap(path)
    if pm.isNull(): return None
    return pm.scaledToHeight(target_h, Qt.SmoothTransformation)

def _confidence_ellipse(x, y, n_std=2.0, num=200):
    x = np.asarray(x); y = np.asarray(y)
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(vals)
    t = np.linspace(0, 2*np.pi, num)
    ellipse = np.column_stack([width/2*np.cos(t), height/2*np.sin(t)])
    R = np.array([[np.cos(np.radians(theta)), -np.sin(np.radians(theta))],
                  [np.sin(np.radians(theta)),  np.cos(np.radians(theta))]])
    ellipse = ellipse @ R.T + np.array([x.mean(), y.mean()])
    return ellipse[:,0], ellipse[:,1]

# ----------------------------
# Data structures
# ----------------------------
@dataclass
class AlgoParams:
    n_components: int = 2
    perplexity: float = 30.0
    learning_rate: float = 200.0
    n_iter: int = 1000
    n_neighbors: int = 15
    min_dist: float = 0.1
    class_label_col: Optional[str] = None

@dataclass
class DatasetConfig:
    name: str
    data_file: Optional[str] = None
    meta_file: Optional[str] = None
    pasted_features: Optional[List[str]] = None
    selected_covariates: List[str] = field(default_factory=list)
    algorithm: str = "PCA"  # PCA | UMAP | t-SNE | PLS-DA
    params: AlgoParams = field(default_factory=AlgoParams)

    data_df: Optional[pd.DataFrame] = None
    meta_df: Optional[pd.DataFrame] = None
    features_available: List[str] = field(default_factory=list)
    covariates_available: List[str] = field(default_factory=list)

# ----------------------------
# Worker thread
# ----------------------------
class DataProcessor(QThread):
    finished = pyqtSignal(str, object)                # dataset_name, payload or error
    progress = pyqtSignal(str, int, int, str)         # dataset_name, done_units, total_units, message

    def __init__(self, cfg: DatasetConfig):
        super().__init__()
        self.cfg = cfg

    def _read_any(self, path: str) -> pd.DataFrame:
        if path.lower().endswith('.csv'):
            return pd.read_csv(path)
        if path.lower().endswith('.xlsx'):
            return pd.read_excel(path)
        if path.lower().endswith('.h5ad'):
            import anndata
            ad = anndata.read_h5ad(path)
            try:  return ad.to_df()
            except Exception: return ad.obs
        raise ValueError('Unsupported file type: '+path)

    def _residualize(self, X: np.ndarray, meta_df: pd.DataFrame, covs: List[str]) -> np.ndarray:
        if not covs: return X
        cols = []
        for c in covs:
            if c not in meta_df.columns: continue
            s = meta_df[c]
            if pd.api.types.is_numeric_dtype(s):
                cols.append(s.values.reshape(-1, 1))
            else:
                enc = OneHotEncoder(sparse=False, handle_unknown='ignore')
                arr = enc.fit_transform(s.astype(str).values.reshape(-1, 1))
                if arr.shape[1] > 1: arr = arr[:, 1:]
                cols.append(arr)
        if not cols: return X
        C = np.column_stack(cols)
        C = np.column_stack([np.ones((C.shape[0], 1)), C])
        beta, *_ = np.linalg.lstsq(C, X, rcond=None)
        return X - (C @ beta)

    def _emit(self, done: int, total: int, msg: str):
        self.progress.emit(self.cfg.name, done, total, msg)

    @staticmethod
    def _compute_pls_vip(pls: PLSRegression, Xs: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """
        VIP scores per feature for PLSRegression.
        Returns array of shape (n_features,) with VIP scores aggregated across components.
        """
        W = pls.x_weights_              # (p, A)
        T = pls.x_scores_               # (n, A)
        Q = pls.y_loadings_             # (q, A)
        p, A = W.shape

        SSY = np.zeros(A)
        for a in range(A):
            t = T[:, a]
            q = Q[:, a]
            SSY[a] = np.sum((t[:, None] @ q[None, :])**2)

        SSY_total = np.sum(SSY) if np.sum(SSY) > 0 else 1.0

        VIP = np.zeros(p)
        for j in range(p):
            num = 0.0
            for a in range(A):
                wja = W[j, a]
                wa = W[:, a]
                denom = np.dot(wa, wa)
                if denom <= 0: continue
                num += SSY[a] * (wja**2 / denom)
            VIP[j] = np.sqrt(p * num / SSY_total)
        return VIP  # length p

    def run(self):
        name = self.cfg.name
        total_units = 8
        done = 0
        try:
            self._emit(done, total_units, "Reading data file…")
            data_df = self._read_any(self.cfg.data_file); done += 1; self._emit(done, total_units, "Data loaded")
            self._emit(done, total_units, "Reading metadata file…")
            meta_df = self._read_any(self.cfg.meta_file); done += 1; self._emit(done, total_units, "Metadata loaded")

            self._emit(done, total_units, "Aligning rows…")
            if len(data_df) != len(meta_df):
                data_df = data_df.reset_index(drop=True)
                meta_df = meta_df.reset_index(drop=True)
            done += 1; self._emit(done, total_units, "Rows aligned")

            self._emit(done, total_units, "Selecting features…")
            if self.cfg.pasted_features:
                keep = [f for f in self.cfg.pasted_features if f in data_df.columns]
                if not keep:
                    raise ValueError(f"{name}: None of the pasted features are in the data.")
                data_df = data_df[keep]
                features_used = keep
            else:
                features_used = list(data_df.columns)
            done += 1; self._emit(done, total_units, f"Using {len(features_used)} features")

            self._emit(done, total_units, "Regressing covariates…")
            X = data_df.values.astype(float)
            X = self._residualize(X, meta_df, self.cfg.selected_covariates)
            done += 1; self._emit(done, total_units, "Covariate regression done")

            self._emit(done, total_units, "Standardizing features…")
            Xs = StandardScaler().fit_transform(X)
            done += 1; self._emit(done, total_units, "Standardization done")

            algo = (self.cfg.algorithm or 'PCA').upper()
            params = self.cfg.params
            self._emit(done, total_units, f"Computing embedding: {algo}…")

            payload = {
                'algorithm': algo,
                'X_scaled': Xs,
                'data_df': data_df,
                'meta_df': meta_df,
                'features_used': features_used,
                'variance_info': None,           # PCA specifics
                'pca_components': None,
                'pls_vip': None,                 # PLS-DA specifics
                'pls_components': None,
                'X_red': None,
                'max_components': 2              # default
            }

            if algo == 'PCA':
                ncomp = max(2, int(params.n_components))
                pca = PCA(n_components=ncomp)
                Xred = pca.fit_transform(Xs)
                payload['X_red'] = Xred
                payload['variance_info'] = {
                    'individual': pca.explained_variance_ratio_.tolist(),
                    'cumulative': np.cumsum(pca.explained_variance_ratio_).tolist(),
                    'eigenvalues': pca.explained_variance_.tolist()
                }
                payload['pca_components'] = pca.components_  # (ncomp, p)
                payload['max_components'] = min(ncomp, Xred.shape[1])

            elif algo in ('T-SNE','TSNE'):
                ts = TSNE(n_components=2, perplexity=float(params.perplexity),
                          learning_rate=float(params.learning_rate), n_iter=int(params.n_iter),
                          init='pca', random_state=42)
                Xred = ts.fit_transform(Xs)
                payload['X_red'] = Xred
                payload['max_components'] = 2

            elif algo == 'UMAP':
                if not HAS_UMAP:
                    raise RuntimeError('UMAP is not installed. Please `pip install umap-learn`.')
                um = UMAP(n_components=max(2, int(params.n_components)),
                          n_neighbors=int(params.n_neighbors), min_dist=float(params.min_dist),
                          random_state=42)
                Xred = um.fit_transform(Xs)
                payload['X_red'] = Xred
                payload['max_components'] = min(int(params.n_components), Xred.shape[1])

            elif algo in ('PLS-DA','PLSDA'):
                col = params.class_label_col
                if not col or col not in meta_df.columns:
                    raise ValueError(f"{name}: For PLS-DA, set a valid class label column in metadata.")
                y = meta_df[col].astype(str).values.reshape(-1,1)
                Y = OneHotEncoder(sparse=False).fit_transform(y)
                ncomp = max(2, int(params.n_components))
                pls = PLSRegression(n_components=ncomp)
                pls.fit(Xs, Y)
                X_scores = pls.x_scores_[:, :2]  # for scatter
                payload['X_red'] = X_scores
                payload['pls_components'] = pls.x_weights_  # (p, ncomp)
                payload['pls_vip'] = self._compute_pls_vip(pls, Xs, Y)  # (p,)
                payload['max_components'] = ncomp

            else:
                raise ValueError(f"{name}: Unknown algorithm '{self.cfg.algorithm}'.")

            done += 1; self._emit(done, total_units, f"{algo} complete")
            self._emit(done, total_units, "Packaging results…")
            done += 1; self._emit(done, total_units, "Done")
            self.finished.emit(name, payload)

        except Exception as e:
            self.finished.emit(name, {'error': f"{e}\n\n{traceback.format_exc()}"})

# ----------------------------
# Plot Controls (per plot)
# ----------------------------
class PlotControlsPanel(QWidget):
    changed = pyqtSignal()

    def __init__(self, data_cols: List[str], meta_cols: List[str],
                 has_pca: bool, has_pls: bool, max_components: int):
        super().__init__()
        self.data_cols = data_cols
        self.meta_cols = meta_cols
        self.has_pca = has_pca
        self.has_pls = has_pls
        self.max_components = max(2, int(max_components))

        root = QVBoxLayout(self)
        tabs = QTabWidget(); root.addWidget(tabs)

        # ===== Plot Type tab =====
        plot_types = ['Scatter (components)']
        if self.has_pca:
            plot_types += ['Biplot (PCA)', 'Loadings (PCA)', 'Scree (PCA)']
        if self.has_pls:
            plot_types += ['VIP (PLS-DA)', 'Loadings (PLS-DA)']

        self.cb_plot_type = QComboBox(); self.cb_plot_type.addItems(plot_types)

        # Manual X/Y first (so they're available for sync)
        self.cb_xcomp = QComboBox(); self.cb_ycomp = QComboBox()
        for i in range(1, self.max_components+1):
            self.cb_xcomp.addItem(str(i)); self.cb_ycomp.addItem(str(i))
        self.cb_xcomp.setCurrentIndex(0); self.cb_ycomp.setCurrentIndex(1 if self.max_components >= 2 else 0)

        # All-pairs dropdown
        self.cb_pair = QComboBox()
        self._populate_pairs()
        self.cb_pair.currentIndexChanged.connect(self._sync_pair_to_xy)
        self.cb_xcomp.currentIndexChanged.connect(self._sync_xy_to_pair)
        self.cb_ycomp.currentIndexChanged.connect(self._sync_xy_to_pair)

        plot_tab = QWidget(); l = QGridLayout(plot_tab); r=0
        l.addWidget(QLabel('Plot type:'), r,0); l.addWidget(self.cb_plot_type, r,1); r+=1
        l.addWidget(QLabel('Component pair:'), r,0); l.addWidget(self.cb_pair, r,1); r+=1
        l.addWidget(QLabel('X component:'), r,0); l.addWidget(self.cb_xcomp, r,1); r+=1
        l.addWidget(QLabel('Y component:'), r,0); l.addWidget(self.cb_ycomp, r,1); r+=1
        tabs.addTab(plot_tab, 'Plot')

        # Hide manual X/Y (pair dropdown is primary)
        self.cb_xcomp.setVisible(False)
        self.cb_ycomp.setVisible(False)

        # ===== Color tab =====
        self.cb_color_mode = QComboBox(); self.cb_color_mode.addItems(['No color', 'By Feature', 'By Covariate', 'KMeans', 'DBSCAN'])
        self.cb_feature = QComboBox(); self.cb_feature.addItems(data_cols)
        self.cb_cov = QComboBox(); self.cb_cov.addItems(meta_cols)
        self.cb_palette_family = QComboBox(); self.cb_palette_family.addItems(['sequential', 'qualitative', 'diverging'])
        self.cb_palette_name = QComboBox(); self._refresh_palette_names()
        self.sb_k = QSpinBox(); self.sb_k.setRange(2,50); self.sb_k.setValue(3)
        self.db_eps = QDoubleSpinBox(); self.db_eps.setRange(0.01,10.0); self.db_eps.setSingleStep(0.05); self.db_eps.setValue(0.5)
        self.sb_min_samples = QSpinBox(); self.sb_min_samples.setRange(1,200); self.sb_min_samples.setValue(5)

        color_tab = QWidget(); l = QGridLayout(color_tab); r=0
        l.addWidget(QLabel('Mode:'), r,0); l.addWidget(self.cb_color_mode, r,1); r+=1
        l.addWidget(QLabel('Feature:'), r,0); l.addWidget(self.cb_feature, r,1); r+=1
        l.addWidget(QLabel('Covariate:'), r,0); l.addWidget(self.cb_cov, r,1); r+=1
        l.addWidget(QLabel('Palette family:'), r,0); l.addWidget(self.cb_palette_family, r,1); r+=1
        l.addWidget(QLabel('Palette name:'), r,0); l.addWidget(self.cb_palette_name, r,1); r+=1
        l.addWidget(QLabel('KMeans k:'), r,0); l.addWidget(self.sb_k, r,1); r+=1
        l.addWidget(QLabel('DBSCAN eps:'), r,0); l.addWidget(self.db_eps, r,1); r+=1
        l.addWidget(QLabel('DBSCAN min_samples:'), r,0); l.addWidget(self.sb_min_samples, r,1); r+=1
        tabs.addTab(color_tab, 'Color')

        # ===== Style tab =====
        self.sb_size = QSpinBox(); self.sb_size.setRange(2, 40); self.sb_size.setValue(8)
        self.db_opacity = QDoubleSpinBox(); self.db_opacity.setRange(0.05,1.0); self.db_opacity.setSingleStep(0.05); self.db_opacity.setValue(0.9)
        self.db_outline = QDoubleSpinBox(); self.db_outline.setRange(0.0,5.0); self.db_outline.setSingleStep(0.1); self.db_outline.setValue(0.0)
        self.cb_show_legend = QCheckBox('Show legend'); self.cb_show_legend.setChecked(True)

        style_tab = QWidget(); l = QGridLayout(style_tab); r=0
        l.addWidget(QLabel('Marker size:'), r,0); l.addWidget(self.sb_size, r,1); r+=1
        l.addWidget(QLabel('Opacity:'), r,0); l.addWidget(self.db_opacity, r,1); r+=1
        l.addWidget(QLabel('Outline width:'), r,0); l.addWidget(self.db_outline, r,1); r+=1
        l.addWidget(self.cb_show_legend, r,0,1,2)
        tabs.addTab(style_tab, 'Style')

        # ===== Guides tab =====
        self.cb_flip_x = QCheckBox('Flip X'); self.cb_flip_y = QCheckBox('Flip Y'); self.cb_swap = QCheckBox('Swap axes')
        self.le_x_title = QLineEdit('Dim1'); self.le_y_title = QLineEdit('Dim2')
        self.cb_hull = QCheckBox('Show convex hull by group')
        self.cb_ellipse = QCheckBox('Show 95% ellipse by group')
        self.cb_guide_group = QComboBox(); self.cb_guide_group.addItems(['<none>'] + meta_cols)

        guides_tab = QWidget(); l = QGridLayout(guides_tab); r=0
        l.addWidget(self.cb_flip_x, r,0); l.addWidget(self.cb_flip_y, r,1); r+=1
        l.addWidget(self.cb_swap, r,0,1,2); r+=1
        l.addWidget(QLabel('X title:'), r,0); l.addWidget(self.le_x_title, r,1); r+=1
        l.addWidget(QLabel('Y title:'), r,0); l.addWidget(self.le_y_title, r,1); r+=1
        l.addWidget(self.cb_hull, r,0,1,2); r+=1
        l.addWidget(self.cb_ellipse, r,0,1,2); r+=1
        l.addWidget(QLabel('Group by:'), r,0); l.addWidget(self.cb_guide_group, r,1); r+=1
        tabs.addTab(guides_tab, 'Guides')

        # ===== Loadings/VIP tab specifics =====
        self.sb_topN = QSpinBox(); self.sb_topN.setRange(2, 200); self.sb_topN.setValue(20)
        self.db_arrow_scale = QDoubleSpinBox(); self.db_arrow_scale.setRange(0.01, 10.0); self.db_arrow_scale.setSingleStep(0.05); self.db_arrow_scale.setValue(1.0)
        self.cb_biplot_labels = QCheckBox('Show feature labels')
        self.cb_loadings_component = QComboBox()
        for i in range(1, self.max_components+1): self.cb_loadings_component.addItem(str(i))

        lv_tab = QWidget(); l = QGridLayout(lv_tab); r=0
        l.addWidget(QLabel('Top-N features:'), r,0); l.addWidget(self.sb_topN, r,1); r+=1
        l.addWidget(QLabel('Biplot arrow scale:'), r,0); l.addWidget(self.db_arrow_scale, r,1); r+=1
        l.addWidget(self.cb_biplot_labels, r,0,1,2); r+=1
        l.addWidget(QLabel('Loadings/VIP component:'), r,0); l.addWidget(self.cb_loadings_component, r,1); r+=1
        tabs.addTab(lv_tab, 'Loadings/VIP')

        # ===== Export tab =====
        self.btn_export_html = QPushButton('Export HTML')
        self.btn_export_png  = QPushButton('Export PNG')
        self.btn_export_jpg  = QPushButton('Export JPG')
        exp = QWidget(); l = QHBoxLayout(exp)
        l.addStretch(1); l.addWidget(self.btn_export_html); l.addWidget(self.btn_export_png); l.addWidget(self.btn_export_jpg); l.addStretch(1)
        tabs.addTab(exp, 'Export')

        # Wiring (use a bubbler to unify signatures)
        self.cb_palette_family.currentTextChanged.connect(self._refresh_palette_names)

        self._connect_change_bubblers([
            self.cb_plot_type, self.cb_pair, self.cb_xcomp, self.cb_ycomp,
            self.cb_color_mode, self.cb_feature, self.cb_cov,
            self.cb_palette_family, self.cb_palette_name,
            self.sb_k, self.db_eps, self.sb_min_samples,
            self.sb_size, self.db_opacity, self.db_outline,
            self.cb_show_legend, self.cb_flip_x, self.cb_flip_y, self.cb_swap,
            self.le_x_title, self.le_y_title,
            self.cb_hull, self.cb_ellipse, self.cb_guide_group,
            self.sb_topN, self.db_arrow_scale, self.cb_biplot_labels,
            self.cb_loadings_component
        ])

        # Disable component selectors when not needed
        self.cb_plot_type.currentIndexChanged.connect(self._toggle_component_controls)
        self._toggle_component_controls()

    # ---- change bubbling helpers ----
    def _bubble_changed(self, *args, **kwargs):
        self.changed.emit()

    def _connect_change_bubblers(self, widgets: List[QWidget]):
        for w in widgets:
            if hasattr(w, 'currentIndexChanged'):
                w.currentIndexChanged.connect(self._bubble_changed)
            if hasattr(w, 'valueChanged'):
                w.valueChanged.connect(self._bubble_changed)
            if hasattr(w, 'stateChanged'):
                w.stateChanged.connect(self._bubble_changed)
            if hasattr(w, 'textChanged'):
                w.textChanged.connect(self._bubble_changed)

    # ---------------------------------
    def _toggle_component_controls(self):
        t = self.cb_plot_type.currentText()
        need_xy = ('Scatter' in t) or ('Biplot' in t)
        self.cb_pair.setEnabled(need_xy)
        self.cb_xcomp.setEnabled(need_xy)
        self.cb_ycomp.setEnabled(need_xy)

    def _refresh_palette_names(self):
        fam = self.cb_palette_family.currentText()
        names = []
        if fam == 'sequential':
            names = sorted([n for n in dir(sequential) if not n.startswith('_')])
        elif fam == 'qualitative':
            names = sorted([n for n in dir(qualitative) if not n.startswith('_')])
        else:
            names = sorted([n for n in dir(diverging) if not n.startswith('_')])
        cur = self.cb_palette_name.currentText()
        self.cb_palette_name.clear(); self.cb_palette_name.addItems(names)
        if cur in names: self.cb_palette_name.setCurrentText(cur)

    def get_palette(self):
        fam = self.cb_palette_family.currentText(); name = self.cb_palette_name.currentText()
        mod = sequential if fam=='sequential' else qualitative if fam=='qualitative' else diverging
        pal = getattr(mod, name, None)
        return list(pal) if pal is not None else None

    # --------- component pair helpers ----------
    def _populate_pairs(self):
        """Fill the pair dropdown with ALL i<j pairs up to max_components."""
        self.cb_pair.blockSignals(True)
        self.cb_pair.clear()
        for i in range(1, self.max_components + 1):
            for j in range(i + 1, self.max_components + 1):
                self.cb_pair.addItem(f"{i} vs {j}", (i - 1, j - 1))  # store zero-based indices
        if self.cb_pair.count() > 0:
            self.cb_pair.setCurrentIndex(0)  # default 1 vs 2
        self.cb_pair.blockSignals(False)
        self._sync_pair_to_xy()

    def _sync_pair_to_xy(self):
        """When the pair dropdown changes, update X/Y component selectors."""
        if self.cb_pair.currentIndex() < 0:
            return
        xi, yi = self.cb_pair.currentData() or (0, 1)
        xi = max(0, min(xi, self.max_components - 1))
        yi = max(0, min(yi, self.max_components - 1))
        if xi == yi:
            yi = min(self.max_components - 1, xi + 1) if xi + 1 < self.max_components else max(0, xi - 1)

        self.cb_xcomp.blockSignals(True)
        self.cb_ycomp.blockSignals(True)
        self.cb_xcomp.setCurrentIndex(xi)
        self.cb_ycomp.setCurrentIndex(yi)
        self.cb_xcomp.blockSignals(False)
        self.cb_ycomp.blockSignals(False)
        self.changed.emit()

    def _sync_xy_to_pair(self):
        """If user changes X/Y manually (even when hidden), reflect it in the pair dropdown."""
        xi = self.cb_xcomp.currentIndex()
        yi = self.cb_ycomp.currentIndex()
        if xi == yi:
            return
        for k in range(self.cb_pair.count()):
            if self.cb_pair.itemData(k) == (xi, yi):
                if k != self.cb_pair.currentIndex():
                    self.cb_pair.blockSignals(True)
                    self.cb_pair.setCurrentIndex(k)
                    self.cb_pair.blockSignals(False)
                break

# ----------------------------
# Main Window
# ----------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('ClustOme (Dual-Dataset + Four Plots + Algo Plots)')
        self.setMinimumSize(1500, 900)

        self.datasets: Dict[str, DatasetConfig] = {
            'Gene': DatasetConfig(name='Gene'),
            'Protein': DatasetConfig(name='Protein')
        }

        # Per dataset: 4 web views, 4 control panels, 4 last figs
        self.plot_views: Dict[str, List[QWebEngineView]] = {}
        self.controls_panels: Dict[str, List[PlotControlsPanel]] = {}
        self.last_fig: Dict[str, List[Optional[go.Figure]]] = {}
        self.payloads: Dict[str, dict] = {}
        self._threads: List[DataProcessor] = []

        # UI bookkeeping
        self.result_plot_tabs: Dict[str, QTabWidget] = {}
        self.result_controls_tabs: Dict[str, QTabWidget] = {}
        self.loading_widgets: Dict[str, Dict[str, QWidget]] = {}
        self.loading_starts: Dict[str, float] = {}
        self.results_info_labels: Dict[str, QLabel] = {}

        self._build_ui()

    # ---------- UI Builders ----------
    def _build_ui(self):
        cw = QWidget(); self.setCentralWidget(cw)
        root = QVBoxLayout(cw)

        # Header
        header_wrap = QFrame()
        header = QHBoxLayout(header_wrap); header.setContentsMargins(8,6,8,6)
        logo = QLabel(); pm_logo = _scale_pixmap(IMAGE_LOGO, 80)
        if pm_logo: logo.setPixmap(pm_logo)
        header.addWidget(logo)
        header.addStretch(1)
        word = QLabel()
        pm_word = _scale_pixmap(IMAGE_WORDMARK, 90)
        if pm_word: word.setPixmap(pm_word)
        else:
            t = QLabel('ClustOme — Multi-Omics Clustering & Visualization'); f = QFont(); f.setPointSize(18); f.setBold(True); t.setFont(f); word = t
        header.addWidget(word); header.addStretch(1)
        def mkbtn(label, url):
            b = QPushButton(label); b.setCursor(QCursor(Qt.PointingHandCursor))
            b.clicked.connect(lambda _=False, u=url: QDesktopServices.openUrl(QUrl(u))); return b
        header.addWidget(mkbtn("GitHub", GITHUB_URL)); header.addWidget(mkbtn("Tutorial", TUTORIAL_URL))
        root.addWidget(header_wrap)

        # Pages
        self.stack = QTabWidget(); root.addWidget(self.stack, 1)
        self.idx_title   = self._build_title_page()
        self.idx_uploads = self._build_upload_page()
        self.idx_settings= self._build_settings_page()
        self.idx_loading = self._build_loading_page()
        self.idx_results = self._build_results_page()

        # Footer
        footer_wrap = QFrame()
        footer = QHBoxLayout(footer_wrap); footer.setContentsMargins(8,6,8,6)
        bch = QLabel(); pm_bch = _scale_pixmap(IMAGE_FOOTER_LEFT, 60)
        if pm_bch: bch.setPixmap(pm_bch)
        footer.addWidget(bch); footer.addStretch(1)
        hms = QLabel(); pm_hms = _scale_pixmap(IMAGE_FOOTER_CENTER, 60)
        if pm_hms: hms.setPixmap(pm_hms)
        footer.addWidget(hms); footer.addStretch(1)
        corr = QLabel(f'<a href="{CORRESPONDENCE_URL}">{CORRESPONDENCE_TEXT}</a>')
        corr.setOpenExternalLinks(True); footer.addWidget(corr)
        root.addWidget(footer_wrap)

    def _section_frame(self, title: str) -> QFrame:
        frame = QFrame(); frame.setObjectName('section')
        frame.setStyleSheet("QFrame#section{border:2px solid #b3d4fc;border-radius:10px;background:#f7fbff}")
        lay = QVBoxLayout(frame)
        lab = QLabel(title); ff = QFont(); ff.setPointSize(12); ff.setBold(True); lab.setFont(ff)
        lay.addWidget(lab); return frame

    def _page_header_footer(self, layout: QVBoxLayout, heading: str, footer_text: str):
        head = QLabel(heading); hf = QFont(); hf.setPointSize(14); hf.setBold(True)
        head.setFont(hf); head.setAlignment(Qt.AlignCenter); layout.insertWidget(0, head)
        foot = QLabel(footer_text); foot.setAlignment(Qt.AlignCenter); layout.addWidget(foot)

    def _build_title_page(self):
        page = QWidget(); outer = QVBoxLayout(page); outer.addStretch(1)
        title = QLabel("Welcome to ClustOme"); tf = QFont(); tf.setPointSize(28); tf.setBold(True)
        title.setFont(tf); title.setAlignment(Qt.AlignCenter); outer.addWidget(title)
        subtitle = QLabel("Dual-Dataset Analysis Platform (Genes + Proteins)")
        sf = QFont(); sf.setPointSize(16); subtitle.setFont(sf); subtitle.setAlignment(Qt.AlignCenter); outer.addWidget(subtitle)
        outer.addStretch(1)
        btn = QPushButton("NEXT → Uploads"); btn.clicked.connect(lambda _=False: self.stack.setCurrentIndex(self.idx_uploads))
        hb = QHBoxLayout(); hb.addStretch(1); hb.addWidget(btn); hb.addStretch(1); outer.addLayout(hb)
        self._page_header_footer(outer, "Title Page", "ClustOme • Title")
        return self.stack.addTab(page, '0) Title')

    def _build_upload_page(self):
        page = QWidget(); outer = QVBoxLayout(page); grid = QGridLayout(); outer.addLayout(grid)
        self.upload_widgets: Dict[str, Dict[str, QWidget]] = {}

        def add_row(row: int, name: str):
            sec = self._section_frame(f'{name} Dataset — Files'); lay = sec.layout()
            hb1 = QHBoxLayout(); btn_data = QPushButton('Choose Data (CSV/XLSX/h5ad)'); lbl_data = QLabel('No file chosen')
            hb1.addWidget(btn_data); hb1.addWidget(lbl_data, 1)
            hb2 = QHBoxLayout(); btn_meta = QPushButton('Choose Metadata (CSV/XLSX/h5ad)'); lbl_meta = QLabel('No file chosen')
            hb2.addWidget(btn_meta); hb2.addWidget(lbl_meta, 1)
            hb3 = QHBoxLayout(); btn_prev_data = QPushButton('Preview Data'); btn_prev_meta = QPushButton('Preview Metadata')
            hb3.addWidget(btn_prev_data); hb3.addWidget(btn_prev_meta); hb3.addStretch(1)
            lay.addLayout(hb1); lay.addLayout(hb2); lay.addLayout(hb3)

            def choose(kind: str, label: QLabel):
                path, _ = QFileDialog.getOpenFileName(self, f'Choose {name} {kind}', '', 'Data (*.csv *.xlsx *.h5ad)')
                if path:
                    label.setText(path)
                    cfg = self.datasets[name]
                    if kind == 'Data': cfg.data_file = path
                    else: cfg.meta_file = path
                self._maybe_enable_settings_population(name)

            btn_data.clicked.connect(lambda _=False: choose('Data', lbl_data))
            btn_meta.clicked.connect(lambda _=False: choose('Metadata', lbl_meta))

            def preview(what: str):
                cfg = self.datasets[name]
                try:
                    df = self._read_any(cfg.data_file if what=='data' else cfg.meta_file)
                    self._show_preview_dialog(df, f'{name} {what.title()} Preview')
                except Exception as e:
                    QMessageBox.warning(self, 'Preview error', str(e))

            btn_prev_data.clicked.connect(lambda _=False: preview('data'))
            btn_prev_meta.clicked.connect(lambda _=False: preview('meta'))

            grid.addWidget(sec, row, 0)
            self.upload_widgets[name] = {'lbl_data': lbl_data, 'lbl_meta': lbl_meta}

        add_row(0, 'Gene'); add_row(1, 'Protein')
        nav = QHBoxLayout(); outer.addLayout(nav); nav.addStretch(1)
        btn_next = QPushButton('Next → Settings'); btn_next.clicked.connect(lambda _=False: self.stack.setCurrentIndex(self.idx_settings))
        nav.addWidget(btn_next)
        self._page_header_footer(outer, "Uploads", "ClustOme • Uploads")
        return self.stack.addTab(page, '1) Uploads')

    def _read_any(self, path: Optional[str]) -> pd.DataFrame:
        if not path: raise ValueError('No file selected.')
        if path.lower().endswith('.csv'): return pd.read_csv(path)
        if path.lower().endswith('.xlsx'): return pd.read_excel(path)
        if path.lower().endswith('.h5ad'):
            import anndata
            ad = anndata.read_h5ad(path)
            try: return ad.to_df()
            except Exception: return ad.obs
        raise ValueError('Unsupported file type.')

    def _build_settings_page(self):
        page = QWidget()
        outer = QVBoxLayout(page)

        # Inner widget holds the real content, then we wrap it in a scroll area
        inner = QWidget()
        inner_v = QVBoxLayout(inner)

        grid = QGridLayout()
        inner_v.addLayout(grid)
        self.settings_widgets: Dict[str, Dict[str, QWidget]] = {}

        def add_settings(col: int, name: str):
            cfg = self.datasets[name]
            sec_feat = self._section_frame(f'{name} — Feature Selection'); lf = sec_feat.layout()
            cb_enable = QCheckBox('Use pasted feature list (one per line or comma-separated)')
            te_features = QTextEdit(); te_features.setPlaceholderText('e.g. GENE1, GENE2, ...'); te_features.setEnabled(False)
            cb_enable.stateChanged.connect(lambda s: te_features.setEnabled(s == Qt.Checked))
            lf.addWidget(cb_enable); lf.addWidget(te_features)

            sec_cov = self._section_frame(f'{name} — Covariates to regress out (from metadata)')
            lc = sec_cov.layout(); lbl_hint = QLabel('(Populate after you choose metadata on the Uploads page)'); lc.addWidget(lbl_hint)
            cov_container = QWidget(); cov_container.setLayout(QVBoxLayout()); lc.addWidget(cov_container)

            sec_algo = self._section_frame(f'{name} — Algorithm & Parameters'); la = sec_algo.layout()
            hb1 = QHBoxLayout(); algo = QComboBox(); algo.addItems(['PCA','UMAP','t-SNE','PLS-DA'])
            hb1.addWidget(QLabel('Algorithm:')); hb1.addWidget(algo); hb1.addStretch(1); la.addLayout(hb1)
            hb_nc = QHBoxLayout(); sp_nc = QSpinBox(); sp_nc.setRange(2,50); sp_nc.setValue(3)
            hb_nc.addWidget(QLabel('n_components:')); hb_nc.addWidget(sp_nc); hb_nc.addStretch(1); la.addLayout(hb_nc)
            hb_ts = QHBoxLayout(); sp_perp = QDoubleSpinBox(); sp_perp.setRange(5,100); sp_perp.setValue(30.0)
            sp_lr = QDoubleSpinBox(); sp_lr.setRange(10,2000); sp_lr.setValue(200.0)
            sp_iter = QSpinBox(); sp_iter.setRange(250,5000); sp_iter.setValue(1000)
            hb_ts.addWidget(QLabel('perplexity:')); hb_ts.addWidget(sp_perp)
            hb_ts.addWidget(QLabel('learning_rate:')); hb_ts.addWidget(sp_lr)
            hb_ts.addWidget(QLabel('n_iter:')); hb_ts.addWidget(sp_iter); hb_ts.addStretch(1); la.addLayout(hb_ts)
            hb_um = QHBoxLayout(); sp_nn = QSpinBox(); sp_nn.setRange(2,200); sp_nn.setValue(15)
            sp_md = QDoubleSpinBox(); sp_md.setRange(0.0,1.0); sp_md.setSingleStep(0.01); sp_md.setValue(0.1)
            hb_um.addWidget(QLabel('n_neighbors:')); hb_um.addWidget(sp_nn)
            hb_um.addWidget(QLabel('min_dist:')); hb_um.addWidget(sp_md); hb_um.addStretch(1); la.addLayout(hb_um)
            hb_pls = QHBoxLayout(); le_lab = QLineEdit(); le_lab.setPlaceholderText('metadata column for class labels')
            hb_pls.addWidget(QLabel('class_label_col:')); hb_pls.addWidget(le_lab); la.addLayout(hb_pls)

            def refresh():
                mode = algo.currentText().upper()
                blocks = {'PCA':[hb_nc], 'T-SNE':[hb_nc,hb_ts], 'UMAP':[hb_nc,hb_um], 'PLS-DA':[hb_nc,hb_pls]}
                for b in [hb_nc, hb_ts, hb_um, hb_pls]:
                    for i in range(b.count()):
                        w = b.itemAt(i).widget()
                        if w: w.setVisible(False)
                for b in blocks.get(mode, []):
                    for i in range(b.count()):
                        w = b.itemAt(i).widget()
                        if w: w.setVisible(True)
            algo.currentTextChanged.connect(lambda _: refresh()); refresh()

            grid.addWidget(sec_feat, 0, col); grid.addWidget(sec_cov, 1, col); grid.addWidget(sec_algo, 2, col)
            self.settings_widgets[name] = {
                'cb_enable_features': cb_enable, 'te_features': te_features, 'cov_container': cov_container,
                'algo_combo': algo, 'sp_nc': sp_nc, 'sp_perp': sp_perp, 'sp_lr': sp_lr, 'sp_iter': sp_iter,
                'sp_nn': sp_nn, 'sp_md': sp_md, 'le_labelcol': le_lab
            }

        add_settings(0, 'Gene'); add_settings(1, 'Protein')
        nav = QHBoxLayout(); inner_v.addLayout(nav)
        back_btn = QPushButton('← Back to Uploads'); back_btn.clicked.connect(lambda _=False: self.stack.setCurrentIndex(self.idx_uploads))
        run_btn = QPushButton('Run → Loading'); run_btn.clicked.connect(self._run_both)
        nav.addWidget(back_btn); nav.addStretch(1); nav.addWidget(run_btn)
        self._page_header_footer(inner_v, "Settings", "ClustOme • Settings")

        # Wrap in scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(inner)

        outer.addWidget(scroll, 1)
        return self.stack.addTab(page, '2) Settings')

    def _maybe_enable_settings_population(self, name: str):
        cfg = self.datasets[name]; w = self.settings_widgets.get(name)
        if not w: return
        if cfg.meta_file:
            try:
                meta = self._read_any(cfg.meta_file); cfg.meta_df = meta
                cont: QWidget = w['cov_container']
                for i in reversed(range(cont.layout().count())):
                    itm = cont.layout().itemAt(i); wid = itm.widget()
                    if wid: wid.setParent(None)
                for col in list(meta.columns):
                    cb = QCheckBox(col); cont.layout().addWidget(cb)
                cont.layout().addStretch(1); cfg.covariates_available = list(meta.columns); cont.update()
            except Exception as e:
                QMessageBox.warning(self, 'Metadata error', str(e))
        if cfg.data_file:
            try:
                df = self._read_any(cfg.data_file); cfg.data_df = df; cfg.features_available = list(df.columns)
            except Exception as e:
                QMessageBox.warning(self, 'Data error', str(e))

    def _build_loading_page(self):
        page = QWidget(); outer = QVBoxLayout(page)
        hint = QLabel("Processing both datasets. ETA is based on completed units.")
        outer.addWidget(hint)
        grid = QGridLayout(); outer.addLayout(grid)
        self.loading_widgets = {}
        def add_loader(col: int, name: str):
            sec = self._section_frame(f'{name} — Loading Status'); lay = sec.layout()
            lbl_step = QLabel("Waiting…"); bar = QProgressBar(); bar.setRange(0, 100); bar.setValue(0); lbl_eta = QLabel("ETA: —")
            lay.addWidget(lbl_step); lay.addWidget(bar); lay.addWidget(lbl_eta)
            grid.addWidget(sec, 0, col)
            self.loading_widgets[name] = {'lbl_step': lbl_step, 'bar': bar, 'lbl_eta': lbl_eta}
        add_loader(0, 'Gene'); add_loader(1, 'Protein')
        self._page_header_footer(outer, "Loading", "ClustOme • Loading")
        return self.stack.addTab(page, '3) Loading')

    def _build_results_page(self):
        page = QWidget()
        outer = QVBoxLayout(page)

        content = QHBoxLayout()
        outer.addLayout(content, 1)

        def make_scroll(widget: QWidget) -> QScrollArea:
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setFrameShape(QFrame.NoFrame)
            sa.setWidget(widget)
            return sa

        def add_result_column(name: str) -> QWidget:
            # ---- Summary ("What to prepare") ----
            summary_sec = self._section_frame(f"{name} — What to prepare")
            summary_label = QLabel("Run first to populate.")
            summary_label.setWordWrap(True)
            summary_label.setTextFormat(Qt.RichText)
            summary_sec.layout().addWidget(summary_label)
            self.results_info_labels[name] = summary_label

            # ---- Plot tabs (scrollable) ----
            plot_tabs_holder = QWidget()
            plot_tabs_layout = QVBoxLayout(plot_tabs_holder)
            plot_tabs_layout.setContentsMargins(0, 0, 0, 0)

            plot_tabs = QTabWidget()
            views = []
            for i in range(4):
                web = QWebEngineView(); web.setMinimumSize(640, 560); prepare_webview(web)
                holder = QWidget(); vbl = QVBoxLayout(holder); vbl.setContentsMargins(6,6,6,6); vbl.addWidget(web)
                views.append(web)
                plot_tabs.addTab(holder, f"Plot {i+1}")

            self.plot_views[name] = views
            self.result_plot_tabs[name] = plot_tabs
            plot_tabs_layout.addWidget(plot_tabs)
            plot_tabs_scroll = make_scroll(plot_tabs_holder)

            # ---- Controls tabs (scrollable, bottom) ----
            ctrl_sec = self._section_frame(f'{name} — Plot Controls')
            ctrl_tabs = QTabWidget()
            self.result_controls_tabs[name] = ctrl_tabs
            ctrl_sec.layout().addWidget(ctrl_tabs)
            ctrl_scroll = make_scroll(ctrl_sec)

            # Sync both ways
            plot_tabs.currentChanged.connect(lambda idx, n=name: self._sync_plot_ctrl_index(n, idx))
            ctrl_tabs.currentChanged.connect(lambda idx, n=name: self._sync_ctrl_plot_index(n, idx))

            # Column layout (controls at the bottom)
            col = QVBoxLayout()
            col.addWidget(summary_sec)
            col.addWidget(plot_tabs_scroll, 2)  # plots first
            col.addWidget(ctrl_scroll, 1)       # controls BELOW plots

            container = QWidget()
            container.setLayout(col)
            return container

        left_col = add_result_column('Gene')
        right_col = add_result_column('Protein')

        content.addWidget(left_col, 1)
        content.addWidget(right_col, 1)

        self._page_header_footer(outer, "Results", "ClustOme • Results")
        return self.stack.addTab(page, '4) Results')

    # ---------- Run & Plot ----------
    def _collect_settings_into_cfg(self, name: str):
        cfg = self.datasets[name]; w = self.settings_widgets[name]
        if w['cb_enable_features'].isChecked():
            raw = w['te_features'].toPlainText().strip()
            toks = [t.strip() for t in raw.replace('\n', ',').split(',') if t.strip()]
            cfg.pasted_features = toks
        else:
            cfg.pasted_features = None
        cfg.selected_covariates = []
        cont: QWidget = w['cov_container']
        for i in range(cont.layout().count()):
            itm = cont.layout().itemAt(i); wid = itm.widget()
            if isinstance(wid, QCheckBox) and wid.isChecked(): cfg.selected_covariates.append(wid.text())
        cfg.algorithm = w['algo_combo'].currentText()
        cfg.params = AlgoParams(
            n_components=int(w['sp_nc'].value()), perplexity=float(w['sp_perp'].value()),
            learning_rate=float(w['sp_lr'].value()), n_iter=int(w['sp_iter'].value()),
            n_neighbors=int(w['sp_nn'].value()), min_dist=float(w['sp_md'].value()),
            class_label_col=w['le_labelcol'].text().strip() or None
        )

    def _run_both(self):
        for name in ['Gene','Protein']:
            self._collect_settings_into_cfg(name)
            cfg = self.datasets[name]
            if not cfg.data_file or not cfg.meta_file:
                QMessageBox.warning(self, f'{name} files missing', f'Please pick Data & Metadata for {name}.')
                return

        for name in ['Gene','Protein']:
            self.loading_starts[name] = time.time()
            wid = self.loading_widgets.get(name, {})
            if wid:
                wid['bar'].setValue(0); wid['lbl_step'].setText("Starting…"); wid['lbl_eta'].setText("ETA: —")
        self.stack.setCurrentIndex(self.idx_loading)

        self.payloads = {}; self._threads = []

        def done(name: str, payload: object):
            self.payloads[name] = payload
            self._on_progress_update(name, 8, 8, "Done")
            if len(self.payloads) == 2: self._after_both_finished()

        for name in ['Gene','Protein']:
            th = DataProcessor(self.datasets[name])
            th.progress.connect(self._on_progress_update)
            th.finished.connect(done)
            th.start()
            self._threads.append(th)

    def _format_eta(self, start_t: float, done: int, total: int) -> str:
        if done <= 0 or total <= 0 or done > total: return "ETA: —"
        elapsed = max(0.001, time.time() - start_t)
        remaining_units = max(0, total - done)
        eta_sec = elapsed * (remaining_units / done)
        m = int(eta_sec // 60); s = int(round(eta_sec % 60))
        return f"ETA: {m:02d}:{s:02d}"

    def _on_progress_update(self, name: str, done: int, total: int, message: str):
        wid = self.loading_widgets.get(name)
        if not wid: return
        wid['lbl_step'].setText(message)
        pct = 0 if total <= 0 else int(round(100.0 * done / total))
        wid['bar'].setValue(min(max(pct, 0), 100))
        start_t = self.loading_starts.get(name, time.time())
        wid['lbl_eta'].setText(self._format_eta(start_t, done, total))

    def _after_both_finished(self):
        errs = []
        for name in ['Gene','Protein']:
            p = self.payloads.get(name, {})
            if isinstance(p, dict) and 'error' in p: errs.append(f"{name}: {p['error']}")
        if errs:
            QMessageBox.critical(self, 'Processing error', '\n\n'.join(errs)); return

        # Install controls per-plot per-dataset and draw
        for name in ['Gene','Protein']:
            p = self.payloads[name]
            data_df, meta_df = p['data_df'], p['meta_df']
            has_pca = (p.get('algorithm','') == 'PCA' and p.get('pca_components') is not None)
            has_pls = (p.get('algorithm','') in ('PLS-DA','PLSDA') and p.get('pls_vip') is not None)
            maxc = int(p.get('max_components', 2))

            panels: List[PlotControlsPanel] = []
            self.last_fig[name] = [None, None, None, None]

            ctrl_tabs = self.result_controls_tabs[name]
            while ctrl_tabs.count(): ctrl_tabs.removeTab(0)
            for i in range(4):
                panel = PlotControlsPanel(data_df.columns.tolist(), meta_df.columns.tolist(), has_pca, has_pls, maxc)
                panels.append(panel)
                ctrl_tabs.addTab(panel, f"Controls {i+1}")
                # Export buttons (clicked has optional bool)
                panel.btn_export_html.clicked.connect(lambda _=False, n=name, idx=i: self._export_plot(n, idx, 'html'))
                panel.btn_export_png.clicked.connect(lambda _=False, n=name, idx=i: self._export_plot(n, idx, 'png'))
                panel.btn_export_jpg.clicked.connect(lambda _=False, n=name, idx=i: self._export_plot(n, idx, 'jpg'))
                # Redraw on any change (no-arg signal)
                panel.changed.connect(lambda n=name, idx=i: self._redraw(n, idx))

            self.controls_panels[name] = panels

            # Presets so plots differ initially
            self._preset_defaults(name, panels, p)

            # Initial draw for all 4 plots
            for i in range(4):
                self._redraw(name, i)

            # Populate the summary "What to prepare" with PCA/VIP guidance
            lbl = self.results_info_labels.get(name)
            if lbl:
                lbl.setText(self._recommended_components_text(p))

        self.stack.setCurrentIndex(self.idx_results)

    def _preset_defaults(self, name: str, panels, payload):
        meta = payload['meta_df']; data = payload['data_df']
        algo = payload.get('algorithm', '')
        cov_cats = [c for c in meta.columns if not pd.api.types.is_numeric_dtype(meta[c])]
        first_cov = cov_cats[0] if cov_cats else (meta.columns[0] if len(meta.columns) else None)

        # Plot 1: Scatter 1-2 no color
        p = panels[0]; p.cb_plot_type.setCurrentText('Scatter (components)');
        p.cb_xcomp.setCurrentIndex(0); p.cb_ycomp.setCurrentIndex(1)
        p._sync_xy_to_pair()
        p.cb_color_mode.setCurrentText('No color')

        # Plot 2: Scatter 2-3 feature color (if available)
        p = panels[1]; p.cb_plot_type.setCurrentText('Scatter (components)')
        if p.max_components >= 3:
            p.cb_xcomp.setCurrentIndex(1); p.cb_ycomp.setCurrentIndex(2)
            p._sync_xy_to_pair()
        if len(data.columns): p.cb_feature.setCurrentText(str(data.columns[0]))
        p.cb_color_mode.setCurrentText('By Feature')

        # Plot 3: Scatter 1-3 covariate color + ellipse guide
        p = panels[2]; p.cb_plot_type.setCurrentText('Scatter (components)')
        if p.max_components >= 3:
            p.cb_xcomp.setCurrentIndex(0); p.cb_ycomp.setCurrentIndex(2)
            p._sync_xy_to_pair()
        p.cb_color_mode.setCurrentText('By Covariate')
        if first_cov:
            p.cb_cov.setCurrentText(first_cov); p.cb_guide_group.setCurrentText(first_cov); p.cb_ellipse.setChecked(True)

        # Plot 4: Algo-specific default
        p = panels[3]
        if algo == 'PCA' and p.has_pca:
            p.cb_plot_type.setCurrentText('Biplot (PCA)')
            p.cb_loadings_component.setCurrentIndex(0); p.sb_topN.setValue(20); p.cb_biplot_labels.setChecked(True)
        elif algo in ('PLS-DA','PLSDA') and p.has_pls:
            p.cb_plot_type.setCurrentText('VIP (PLS-DA)'); p.sb_topN.setValue(20)
        else:
            p.cb_plot_type.setCurrentText('Scatter (components)')

    def _redraw(self, name: str, plot_idx: int):
        p = self.payloads[name]
        panel = self.controls_panels[name][plot_idx]
        algo = p.get('algorithm', '')
        data = p['data_df']; meta = p['meta_df']; feats = np.array(p['features_used'])

        plot_type = panel.cb_plot_type.currentText()
        pal = panel.get_palette()

        # Common for Scatter/Biplot
        Xred = p.get('X_red', None)
        maxc = int(p.get('max_components', 2))
        xi = min(max(0, panel.cb_xcomp.currentIndex()), maxc-1)
        yi = min(max(0, panel.cb_ycomp.currentIndex()), maxc-1)
        if Xred is None and ('Scatter' in plot_type or 'Biplot' in plot_type):
            fig = go.Figure(); fig.update_layout(title=f"{name}: No embedding to plot"); self._show(name, plot_idx, fig); return

        if plot_type == 'Scatter (components)' or (plot_type == 'Biplot (PCA)' and Xred is not None):
            x = Xred[:, xi].copy(); y = Xred[:, yi].copy()
            if panel.cb_swap.isChecked(): x, y = y, x
            if panel.cb_flip_x.isChecked(): x = -x
            if panel.cb_flip_y.isChecked(): y = -y
            df = pd.DataFrame({'x': x, 'y': y})

            # coloring
            mode = panel.cb_color_mode.currentText(); legend_name = None
            if mode == 'By Feature':
                col = panel.cb_feature.currentText()
                if col in data.columns: df['color'] = data[col].values
            elif mode == 'By Covariate':
                col = panel.cb_cov.currentText()
                if col in meta.columns:
                    df['color'] = meta[col].values; legend_name = col
            elif mode == 'KMeans':
                k = int(panel.sb_k.value()); lab = KMeans(n_clusters=k, n_init='auto', random_state=42).fit_predict(Xred[:, [xi, yi]])
                df['color'] = lab.astype(str); legend_name = 'cluster'
            elif mode == 'DBSCAN':
                eps = float(panel.db_eps.value()); ms = int(panel.sb_min_samples.value())
                lab = DBSCAN(eps=eps, min_samples=ms).fit(Xred[:, [xi, yi]]).labels_.astype(str)
                df['color'] = lab; legend_name = 'dbscan'

            marker_style = dict(size=int(panel.sb_size.value()), opacity=float(panel.db_opacity.value()),
                                line=dict(width=float(panel.db_outline.value())))
            if 'color' in df:
                fig = px.scatter(df, x='x', y='y', color='color', color_discrete_sequence=pal,
                                 color_continuous_scale=pal, labels={'color': legend_name} if legend_name else None)
            else:
                fig = px.scatter(df, x='x', y='y')
            fig.update_traces(marker=marker_style)
            # Guides
            gcol = panel.cb_guide_group.currentText()
            if gcol != '<none>' and gcol in meta.columns:
                groups = meta[gcol].astype(str).values
                for g in np.unique(groups):
                    idx = np.where(groups == g)[0]
                    gx, gy = x[idx], y[idx]
                    if panel.cb_hull.isChecked() and len(idx) >= 3:
                        try:
                            hull = ConvexHull(np.c_[gx, gy]); hv = hull.vertices
                            hx = np.r_[gx[hv], gx[hv][0]]; hy = np.r_[gy[hv], gy[hv][0]]
                            fig.add_trace(go.Scatter(x=hx, y=hy, mode='lines', name=f'hull {g}', showlegend=False))
                        except Exception:
                            pass
                    if panel.cb_ellipse.isChecked() and len(idx) >= 3:
                        ex, ey = _confidence_ellipse(gx, gy)
                        fig.add_trace(go.Scatter(x=ex, y=ey, mode='lines', name=f'ellipse {g}', showlegend=False))

            # Biplot overlay (PCA only)
            if plot_type == 'Biplot (PCA)':
                comps = p.get('pca_components', None)
                if comps is not None and xi < comps.shape[0] and yi < comps.shape[0]:
                    comp_x = comps[xi, :]; comp_y = comps[yi, :]
                    topN = int(panel.sb_topN.value()); scale = float(panel.db_arrow_scale.value())
                    order = np.argsort(-(comp_x**2 + comp_y**2))[:topN]
                    for i in order:
                        fx, fy = comp_x[i]*scale, comp_y[i]*scale
                        fig.add_trace(go.Scatter(x=[0, fx], y=[0, fy], mode='lines', line=dict(width=1), showlegend=False,
                                                 hovertext=feats[i], hoverinfo='text'))
                        if panel.cb_biplot_labels.isChecked():
                            fig.add_trace(go.Scatter(x=[fx], y=[fy], mode='text', text=[feats[i]], showlegend=False))

            fig.update_layout(margin=dict(l=20, r=20, t=30, b=20),
                              showlegend=panel.cb_show_legend.isChecked(),
                              xaxis_title=panel.le_x_title.text(), yaxis_title=panel.le_y_title.text(),
                              title=f"{name} — {plot_type} ({xi+1} vs {yi+1})")
            self._show(name, plot_idx, fig)
            return

        if plot_type == 'Loadings (PCA)':
            comps = p.get('pca_components', None)
            if comps is None:
                fig = go.Figure(); fig.update_layout(title=f"{name}: PCA loadings not available"); self._show(name, plot_idx, fig); return
            ci = panel.cb_loadings_component.currentIndex()  # 0-based
            if ci >= comps.shape[0]: ci = 0
            load = comps[ci, :]
            topN = int(panel.sb_topN.value())
            idx = np.argsort(np.abs(load))[::-1][:topN]
            fig = go.Figure(go.Bar(x=feats[idx], y=load[idx]))
            fig.update_layout(title=f"{name} — PCA Loadings (PC{ci+1})", xaxis_title="Feature", yaxis_title="Loading")
            self._show(name, plot_idx, fig); return

        if plot_type == 'Scree (PCA)':
            var = p.get('variance_info', None)
            if var is None or 'individual' not in var:
                fig = go.Figure(); fig.update_layout(title=f"{name}: Scree not available"); self._show(name, plot_idx, fig); return
            vals = np.array(var['individual'])
            fig = go.Figure(go.Bar(x=[f'PC{i+1}' for i in range(len(vals))], y=vals))
            fig.update_layout(title=f"{name} — Scree Plot", xaxis_title="Component", yaxis_title="Explained Variance Ratio")
            self._show(name, plot_idx, fig); return

        if plot_type == 'VIP (PLS-DA)':
            vip = p.get('pls_vip', None)
            if vip is None:
                fig = go.Figure(); fig.update_layout(title=f"{name}: VIP not available"); self._show(name, plot_idx, fig); return
            topN = int(panel.sb_topN.value()); idx = np.argsort(vip)[::-1][:topN]
            fig = go.Figure(go.Bar(x=feats[idx], y=vip[idx]))
            fig.update_layout(title=f"{name} — VIP Scores (PLS-DA)", xaxis_title="Feature", yaxis_title="VIP")
            self._show(name, plot_idx, fig); return

        if plot_type == 'Loadings (PLS-DA)':
            P = p.get('pls_components', None)  # (p, ncomp)
            if P is None:
                fig = go.Figure(); fig.update_layout(title=f"{name}: PLS-DA loadings not available")
                self._show(name, plot_idx, fig); return
            ci = panel.cb_loadings_component.currentIndex()
            ci = max(0, min(ci, P.shape[1]-1))
            load = P[:, ci]
            topN = int(panel.sb_topN.value())
            idx = np.argsort(np.abs(load))[::-1][:topN]
            fig = go.Figure(go.Bar(x=feats[idx], y=load[idx]))
            fig.update_layout(title=f"{name} — PLS-DA Loadings (Comp {ci+1})",
                              xaxis_title="Feature", yaxis_title="Loading")
            self._show(name, plot_idx, fig); return

        fig = go.Figure(); fig.update_layout(title=f"{name}: Plot type not supported here.")
        self._show(name, plot_idx, fig)

    def _show(self, name: str, plot_idx: int, fig: go.Figure):
        self.last_fig[name][plot_idx] = fig
        show_plot_in_webview(self.plot_views[name][plot_idx], fig)

    def _export_plot(self, name: str, plot_idx: int, ext: str):
        fig = self.last_fig.get(name, [None]*4)[plot_idx]
        if fig is None:
            QMessageBox.warning(self, 'Export', 'No plot to export yet.'); return
        base, _ = QFileDialog.getSaveFileName(self, f'Save {name} Plot {plot_idx+1} as .{ext}',
                                              f'{name}_plot{plot_idx+1}.{ext}', f'*.{ext}')
        if not base: return
        path = base if base.lower().endswith(f'.{ext}') else base + f'.{ext}'
        if ext == 'html':
            with open(path, 'w', encoding='utf-8') as f:
                f.write(pio.to_html(fig, full_html=True, include_plotlyjs='inline'))
        else:
            try:
                fig.write_image(path)
            except Exception as e:
                QMessageBox.warning(self, 'Export image',
                    "Static export requires 'kaleido' (pip install -U kaleido)\n\n"+str(e)); return
        QMessageBox.information(self, 'Saved', f'Saved to:\n{path}')

    # ---------- Helpers ----------
    def _show_preview_dialog(self, df: pd.DataFrame, title: str):
        from PyQt5.QtWidgets import QDialog, QTableWidget, QTableWidgetItem, QVBoxLayout
        dlg = QDialog(self); dlg.setWindowTitle(title); dlg.resize(800, 500)
        lay = QVBoxLayout(dlg); tbl = QTableWidget(); lay.addWidget(tbl)
        n = min(50, len(df)); m = min(12, len(df.columns))
        tbl.setRowCount(n); tbl.setColumnCount(m); tbl.setHorizontalHeaderLabels(list(df.columns[:m]))
        for i in range(n):
            for j in range(m):
                tbl.setItem(i, j, QTableWidgetItem(str(df.iloc[i, j])))
        dlg.exec_()

    def _sync_plot_ctrl_index(self, name: str, idx: int):
        tabs = self.result_controls_tabs.get(name)
        if tabs and tabs.currentIndex() != idx: tabs.setCurrentIndex(idx)

    def _sync_ctrl_plot_index(self, name: str, idx: int):
        tabs = self.result_plot_tabs.get(name)
        if tabs and tabs.currentIndex() != idx: tabs.setCurrentIndex(idx)

    # ---------- Summary helper ----------
    def _recommended_components_text(self, payload: dict) -> str:
        """
        HTML summary: which PCs to prepare (PCA) and how to use VIP/Loadings (PLS-DA).
        """
        algo = payload.get('algorithm', '')
        lines = []

        # PCA guidance
        if algo == 'PCA' and payload.get('variance_info'):
            var_info = payload['variance_info']
            indiv = np.array(var_info.get('individual', []), dtype=float)   # per-PC variance ratio
            cum = np.array(var_info.get('cumulative', []), dtype=float)     # cumulative

            k90 = None
            for i, c in enumerate(cum, start=1):
                if c >= 0.90:
                    k90 = i
                    break
            if k90 is None and len(cum):
                k90 = len(cum)

            pcs_text = ", ".join([f"PC{i+1} ({indiv[i]*100:.1f}%)" for i in range(min(len(indiv), 6))])
            lines.append("<b>PCA components:</b> prepare the first <b>{}</b> PCs (≈90% cumulative variance).".format(k90 if k90 else 2))
            if len(indiv):
                lines.append(f"Top PCs by variance: {pcs_text}")
            if len(cum) and k90:
                lines.append(f"Cumulative after PC{k90}: <b>{cum[k90-1]*100:.1f}%</b>")
            lines.append("Inspect <i>Scree (PCA)</i> to verify K, <i>Loadings (PCA)</i> for top features, and <i>Biplot (PCA)</i> for feature arrows.")

        # PLS-DA guidance
        if algo in ('PLS-DA', 'PLSDA'):
            vip = payload.get('pls_vip', None)
            ncomp = int(payload.get('max_components', 2))
            if vip is not None:
                lines.append("<b>PLS-DA components:</b> prepare components <b>1…{}</b> for class separation.".format(ncomp))
                lines.append("Use <i>VIP (PLS-DA)</i> to rank features (rule of thumb: VIP ≥ 1 indicates importance).")
            else:
                lines.append("<b>PLS-DA:</b> set a valid class label column in Settings to populate VIP.")

        if not lines:
            lines.append("Run an analysis to populate component and VIP guidance here.")

        return "<br/>".join(lines)

# ----------------------------
# main
# ----------------------------
def main():
    QCoreApplication.setAttribute(Qt.AA_UseSoftwareOpenGL, True)
    app = QApplication(sys.argv)
    win = MainWindow(); win.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
