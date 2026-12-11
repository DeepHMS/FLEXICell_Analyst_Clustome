<p align="center">
  <img src="figures/FLEXICell_Analyst_logo.png" width="120" alt="FLEXI-Cell Analyst logo">
</p>

<h1 align="center">FLEXI-Cell Analyst</h1>

<p align="center">
  <b>End-to-end analysis of single-cell proteomics data — from sample metadata to single-cell protein and peptide biomarkers.</b>
</p>

<p align="center">
  <img src="figures/FLEXICell_Analyst_animation.gif" width="260" alt="Single cells forming clusters">
</p>

<p align="center">
  <a href="https://deepbiswas-flexicell-analyst.hf.space/"><img src="https://img.shields.io/badge/Open%20the%20app-FLEXI--Cell%20Analyst-7CC8F2?style=for-the-badge&labelColor=0B6BA8" alt="Open the app"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-2.2-0B6BA8" alt="Version 2.2">
  <img src="https://img.shields.io/badge/runs%20in-web%20browser-0B6BA8" alt="Runs in the web browser">
  <img src="https://img.shields.io/badge/no%20installation-required-0B6BA8" alt="No installation required">
</p>

---

## Overview

Single-cell proteomics (SCP) measures proteins — the functional molecules of the cell — directly in individual cells. Its data bring their own challenges: many missing values that depend on abundance, failed cells and empty wells, strong batch effects between LC-MS runs, and the need to tell real biology from technical noise.

**FLEXI-Cell Analyst** brings the complete SCP workflow into one guided, browser-based application. Researchers upload the output of DIA-NN, FragPipe, Spectronaut or MaxQuant together with a sample table, and move step by step through quality control, preprocessing, cell-type discovery, differential analysis and biomarker modelling. Every step produces publication-ready figures and an automatically written methods paragraph.

The **Clustome** module goes one step further: it places single-cell transcriptomes and single-cell proteomes side by side on their shared genes, so RNA and protein can be compared cell type by cell type.

### Access

FLEXI-Cell Analyst runs entirely online. No installation, programming or account is needed.

<p align="center">
  <a href="https://deepbiswas-flexicell-analyst.hf.space/"><b>➜ https://deepbiswas-flexicell-analyst.hf.space/</b></a>
</p>

A built-in demonstration dataset can be loaded with one click to explore every feature before using your own data.

---

## Highlights

- **Guided ten-step pipeline** — each step unlocks the next, with sensible defaults and explanations of every option.
- **Single-cell-specific quality control** — median peptide CV per cell (SCoPE2 / *scp* approach), negative-control comparison, cell-size proxy and abundance-dependent missingness.
- **Detection-aware statistics** — values filled in by imputation are never counted as detections, so “present / absent” markers stay honest.
- **Peptide-level evidence** — protein-level findings are checked against their individual peptides; by default, a change counts as supported only when at least three peptides agree.
- **Robust batch handling** — ComBat, linear-model correction and Harmony integration, with automatic confounding checks and before/after mixing scores.
- **Clustome** — transcriptome–proteome comparison on shared genes, with synchronised side-by-side UMAPs.
- **Publication-ready output** — vector SVG and high-resolution PNG at journal sizes, a complete PDF report, and all result tables in one archive.
- **Light and dark themes**, colour-blind-safe palettes and fully adjustable plot styles.

---

## The analysis workflow

| Step | Module | What it does |
|:---:|---|---|
| 1 | **Data & mapping** | Imports protein and (optionally) peptide/precursor matrices and links every run to its metadata, recognising full file paths and instrument file extensions automatically. |
| 2 | **Experimental design** | Summarises groups, visualises the design hierarchy and flags confounding between biology and batch before any analysis starts. |
| 3 | **Cell quality control** | Per-cell identifications, total ion current, median peptide CV, data completeness, dynamic range, identification overlap and sample correlation, with automatic outlier flags. |
| 4 | **Outlier removal** | Removes failed cells and controls by lasso selection on a PCA, by QC flag or by label — every removal can be undone. |
| 5 | **Preprocessing** | Feature filtering (global or per group), normalisation (median, TIC, quantile), imputation (kNN, MinProb, hybrid and others) and batch correction. |
| 6 | **Embedding & clusters** | PCA, UMAP and t-SNE; Louvain, k-means, hierarchical and HDBSCAN clustering; resolution scan; diffusion pseudotime. |
| 7 | **Cell-type markers** | One-versus-rest marker discovery with dot plots and single-cell heatmaps, plus protein co-variation modules. |
| 8 | **Differential & peptides** | Two-group and multi-group testing, presence/absence analysis and peptide-level support for every protein hit. |
| 9 | **Biomarker panel** | Cross-validated classifiers that identify compact protein or peptide panels separating cell groups. |
| 10 | **Report & export** | Methods text, PDF report, result tables and figure export. |
| ✦ | **Clustome** | Side-by-side comparison of single-cell transcriptome and proteome data on shared genes. |

---

## Gallery

*All figures were produced in FLEXI-Cell Analyst using its built-in demonstration data.*

<p align="center">
  <img src="figures/FLEXICell_Analyst_Software_Figure_1.png" width="100%" alt="Figure 1">
</p>

**Figure 1 | Experimental design overview.** Number of cells per metadata group (cell type, sample type, LC batch, plate), the design hierarchy as a sunburst chart, the flow of samples across metadata layers, and a design-balance heatmap of LC batch × cell type. Together these views reveal unbalanced or confounded designs before any statistics are run.

<p align="center">
  <img src="figures/FLEXICell_Analyst_Software_Figure_2.png" width="100%" alt="Figure 2">
</p>

**Figure 2 | Single-cell quality control.** Total ion current per cell type, with negative controls clearly separated; total ion current versus protein identifications, with flagged cells highlighted; total ion current versus measured cell diameter as a cell-size proxy; data completeness across cells; missingness versus abundance, showing the abundance-dependent dropout typical of SCP; and the dynamic range of the proteome.

<p align="center">
  <img src="figures/FLEXICell_Analyst_Software_Figure_3.png" width="100%" alt="Figure 3">
</p>

**Figure 3 | Biomarkers at single-cell resolution.** The top proteins selected by a cross-validated classifier to distinguish one cell type from all other cells, shown as the abundance of every individual cell. The panel table reports how often each protein was selected across folds, its model weight, single-protein AUROC, fold change and peptide-level support.

<p align="center">
  <img src="figures/Clustome_Software_Figure_4.png" width="100%" alt="Figure 4">
</p>

**Figure 4 | Clustome: transcriptome and proteome side by side.** UMAPs of the single-cell transcriptome and the single-cell proteome built on their shared genes and aligned on matched cell types; zooming in one view zooms the other. Below, the similarity between groups across the two modalities (best matches outlined), unsupervised matching of clusters found independently in each dataset, and cluster composition.

<p align="center">
  <img src="figures/Clustome_Software_Figure_5.png" width="100%" alt="Figure 5">
</p>

**Figure 5 | Clustome: RNA–protein concordance.** Fold-change concordance between transcript and protein for one cell type versus the rest, with genes classified as concordant, opposite, RNA-only or protein-only; overall agreement of mean transcript and mean protein levels; and the distribution of per-gene RNA–protein correlation across matched cell types.

---

## Statistical methods

| Analysis | Methods available |
|---|---|
| Two-group comparison | Moderated *t*-test (limma-style empirical Bayes), Welch *t*, Student *t*, Mann–Whitney *U*, permutation test |
| Single-cell–specific tests | Hurdle test combining detection and abundance; linear model with covariates (e.g. batch, cell size) |
| Replicate-aware tests | Pseudobulk by donor or sample; paired test on pseudobulk pairs |
| Multi-group comparison | One-way ANOVA, Kruskal–Wallis, with Tukey HSD post-hoc comparisons |
| Presence / absence | Fisher's exact test on detection before imputation |
| Effect sizes | log2 fold change, Hedges' *g*, AUROC |
| Multiple testing | Benjamini–Hochberg, Benjamini–Yekutieli, Storey *q*-value, Holm, Bonferroni |
| Batch correction | ComBat (mean and variance, or mean only), limma-style linear model with several factors and covariates, per-batch centring, Harmony (embedding only) |
| Biomarker models | L2 and L1 (lasso) logistic regression, random forest, linear SVM; repeated stratified cross-validation with in-fold feature selection |

---

## Clustome in brief

Clustome compares a single-cell transcriptome with a single-cell proteome using the genes measured in both.

- **Input:** an expression matrix and a metadata table for each data set, as CSV files. Raw RNA counts are normalised automatically. Seurat, SCT and AnnData objects can be exported to CSV with the companion tool **SC Data-Converter**.
- **Gene selection:** all shared genes, or a user-supplied gene list intersected with them.
- **Group modes:** *matched* (cell types with the same name are compared directly) or *unmatched* (each data set keeps its own groups and is linked only through shared genes).
- **Views:** synchronised side-by-side UMAPs, group and cluster similarity, supervised and unsupervised heatmaps, side-by-side dot plots, a gene explorer for single genes and gene modules, and RNA–protein concordance analysis.

---

## Supported input

| Data | Accepted formats |
|---|---|
| Protein matrix | DIA-NN `pg_matrix.tsv`, FragPipe `combined_protein.tsv`, Spectronaut and MaxQuant exports, or any table with one row per protein and one column per run (`.tsv`, `.csv`, `.xlsx`) |
| Peptide / precursor matrix *(optional)* | DIA-NN `pr_matrix.tsv`, FragPipe `combined_peptide.tsv` or equivalent |
| Sample metadata | One row per run, with a run-name column and any grouping columns (cell type, batch, plate) or numeric covariates (e.g. cell diameter) |
| Clustome | Expression CSV and metadata CSV for each modality; optional gene list (`.txt`) |

---

## Outputs

- **Figures** as vector SVG or PNG at 300–1200 dpi, with exact physical sizes for single-, 1.5- and double-column layouts and a white publication background.
- **PDF report** with the user's name and date, dataset summary, methods, key result tables and all figures.
- **Results archive** containing processed matrices, detection masks, QC metrics, embeddings, marker and differential results, the biomarker panel, the methods text and all parameters used.

---

## Data handling

Uploaded data are processed only for the active session and are not stored permanently; sessions are cleared after a period of inactivity and whenever the service restarts. The application is hosted on Hugging Face Spaces — please upload only data you are permitted to share with a third-party hosting service.

---

## About this repository

This repository introduces FLEXI-Cell Analyst and shares a **simplified reference implementation** of a few of its core ideas, for transparency and teaching. The full application, including its interface, advanced statistics, batch correction, Clustome and reporting, is available online only.

| Path | Contents |
|---|---|
| `flexicell_lite/qc.py` | Per-cell QC metrics, median peptide CV per cell, MAD-based outlier flags |
| `flexicell_lite/preprocess.py` | Per-group protein filtering, median normalisation, left-censored (MinProb) imputation |
| `flexicell_lite/stats.py` | Welch *t*-test with Benjamini–Hochberg correction and a detection (presence/absence) test |
| `flexicell_lite/clustome.py` | Shared-gene matching and RNA–protein group similarity |
| `run_example.py` | A short end-to-end example on simulated data |
| `figures/` | Logo and the figures shown above |

The example uses only NumPy, pandas and SciPy and runs with `python run_example.py`. These simplified functions illustrate the concepts; they are not the code behind the online application and will not reproduce its results.

## Version history

| Version | Highlights |
|---|---|
| **2.2** | PDF report, matched Clustome demonstration data, interface refinements |
| **2.1** | Clustome module; extended statistics and batch correction; plot style controls |
| **2.0** | FLEXI-Cell Analyst: new web application with a ten-step pipeline |
| **1.0** | [SCP-Analyst](https://github.com/DeepHMS/SCP-Analyst), the original Streamlit application |

---

## Citing

If FLEXI-Cell Analyst contributes to your research, publication, presentation or analysis workflow, please acknowledge FLEXI-Cell Analyst in the appropriate section of your work.

## Developer

**[Dr. Deeptarup Biswas](https://www.linkedin.com/in/deeptarup-biswas-039825178/)**<br>
Boston Children's Hospital, Harvard Medical School

Questions, problems and feature requests are welcome through this repository's Issues tab.

## Copyright

© 2026 Deeptarup Biswas. All rights reserved. No licence is granted to copy, modify or redistribute this software without the developer's written permission. FLEXI-Cell Analyst is an analysis aid: users remain responsible for their data and for checking and interpreting the results.

<sub>FLEXI-Cell Analyst is built with FastAPI, pandas, NumPy, SciPy, scikit-learn, UMAP, Harmony, Plotly and ReportLab, and uses the IBM Plex typeface. These components remain under their own licences.</sub>
