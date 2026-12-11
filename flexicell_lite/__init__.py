"""FLEXI-Cell Lite: simplified reference implementations of selected
single-cell proteomics (SCP) analysis steps used in FLEXI-Cell Analyst.

This package is a teaching companion. It is NOT the FLEXI-Cell Analyst
application; the full tool is available online at
https://deepbiswas-flexicell-analyst.hf.space/
"""
from .qc import cell_qc, median_cv_per_cell, mad_flags
from .preprocess import filter_proteins, median_normalise, minprob_impute
from .stats import compare_two_groups
from .clustome import shared_genes, group_similarity

__all__ = ["cell_qc", "median_cv_per_cell", "mad_flags", "filter_proteins", "median_normalise",
           "minprob_impute", "compare_two_groups", "shared_genes", "group_similarity"]
__version__ = "0.1.0"
