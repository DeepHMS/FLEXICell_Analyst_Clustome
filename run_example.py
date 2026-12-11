"""Small end-to-end example on simulated data.

Run:  python run_example.py
"""
import numpy as np
import pandas as pd
import flexicell_lite as fl

rng = np.random.default_rng(1)

# ---- simulate 300 proteins x 60 cells of two cell types, with peptides --------
types = np.array(["Neuron"] * 30 + ["Astrocyte"] * 30)
cells = [f"cell{i:02d}" for i in range(60)]
proteins = [f"P{i:03d}" for i in range(300)]
level = rng.normal(16, 2, 300)[:, None] + rng.normal(0, 0.4, (300, 60))
level[:15, types == "Neuron"] += 2.5            # 15 neuron-enriched proteins
level[15:30, types == "Astrocyte"] += 2.5       # 15 astrocyte-enriched proteins
peptide_rows, protein_of = [], []
for i, prot in enumerate(proteins):
    for k in range(rng.integers(1, 6)):
        peptide_rows.append(level[i] + rng.normal(0, 0.3, 60))
        protein_of.append(prot)
pep_log = np.array(peptide_rows)
detected = rng.random(pep_log.shape) < 1 / (1 + np.exp(-(pep_log - 14.5) * 1.5))
peptides = pd.DataFrame(np.where(detected, 2 ** pep_log, np.nan), columns=cells)
protein_of = pd.Series(protein_of, index=peptides.index)
X = peptides.groupby(protein_of.values).sum(min_count=1)          # protein = sum of peptides
groups = pd.Series(types, index=cells)

# ---- 1. quality control --------------------------------------------------------
qc = fl.cell_qc(X)
qc["median_CV"] = fl.median_cv_per_cell(peptides, protein_of)
qc["low_IDs"] = fl.mad_flags(np.log10(qc["n_proteins"]), low_only=True)
print("QC summary\n", qc.describe().round(2).loc[["mean", "min", "max"]], "\n")

# ---- 2. preprocessing ------------------------------------------------------------
Xf = fl.filter_proteins(X, groups, min_pct=50)
L = fl.median_normalise(Xf)
detected_mask = L.notna()
Li = fl.minprob_impute(L)
print(f"Proteins kept after per-group filtering: {len(Xf)} of {len(X)}\n")

# ---- 3. differential analysis -------------------------------------------------------
neurons, astros = list(groups.index[groups == "Neuron"]), list(groups.index[groups == "Astrocyte"])
res = fl.compare_two_groups(Li, detected_mask, neurons, astros)
print("Top differences (Neuron vs Astrocyte)\n", res.head(8).to_string(float_format=lambda v: f"{v:.3g}"), "\n")

# ---- 4. Clustome basics: compare with a simulated transcriptome ------------------------
rna = pd.DataFrame(np.log1p(rng.poisson(np.exp((level[:, :] - 16) / 2.5))), index=proteins, columns=cells)
genes = fl.shared_genes(rna.index, Li.index)
sim = fl.group_similarity(rna.loc[genes], groups, Li.loc[genes], groups)
print("RNA-protein group similarity (Spearman)\n", sim.round(2))
