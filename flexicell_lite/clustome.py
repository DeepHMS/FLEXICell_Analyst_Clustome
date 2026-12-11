"""Basic transcriptome-proteome comparison on shared genes."""
import numpy as np
import pandas as pd


def shared_genes(rna_genes, protein_genes):
    """Gene symbols present in both data sets (case-insensitive)."""
    norm = lambda g: str(g).split(";")[0].strip().upper()
    return sorted({norm(g) for g in rna_genes} & {norm(g) for g in protein_genes})


def group_similarity(rna: pd.DataFrame, rna_groups: pd.Series, prot: pd.DataFrame, prot_groups: pd.Series) -> pd.DataFrame:
    """Spearman correlation between the average profiles of each RNA group and each protein group.

    rna, prot : log-scale matrices (genes x cells) restricted to the same shared genes
    A high value on the diagonal means the same cell type looks alike in both modalities.
    """
    def zmeans(M, groups):
        Z = M.sub(M.mean(axis=1), axis=0).div(M.std(axis=1).replace(0, 1), axis=0)
        return Z.T.groupby(groups.reindex(M.columns).values).mean().T

    R, P = zmeans(rna, rna_groups), zmeans(prot, prot_groups)
    genes = R.index.intersection(P.index)
    return pd.DataFrame({p: [R.loc[genes, r].corr(P.loc[genes, p], method="spearman") for r in R.columns]
                         for p in P.columns}, index=R.columns)
