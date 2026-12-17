# Real data

Raw files live in the ignored `data/raw/` and are not distributed.

## Nutrimouse

40 mice, gene view with 120 features, lipid view with 21 features.
Exported from the R CCA 1.2.2 package by `benchmarks/export_nutrimouse.R`
into `data/raw/nutrimouse/`. Source: Martin et al. (2007), R package CCA,
GPL (>= 2). Diet and genotype labels are not part of the feature matrices.

## TCGA breast: mRNA and miRNA

`breast.TCGA` from the mixOmics repository, revision
`54ada5c074a34a3466d2f30c54c54e43753170d3`; only the data object is
downloaded, the package itself is not installed. Expected SHA-256 is pinned
in `benchmarks/real_data.py`.

- X: mRNA, 200 features. Y: miRNA, 184 features.
- Published split: 150 train / 70 test, kept as is.
- Each subject is one sample with two paired molecular measurements.
- Subtype labels are not used as features or for splitting.

The loader verifies ID order and uniqueness, absence of train/test overlap,
exact paired duplicates and nonfinite values. Limitation: the published
subset is already normalised and heavily filtered upstream, so the external
test measures transferability within that subset, not the full raw-measurement
pipeline. The dataset was chosen for paired assays and the p>n regime before
any test correlation was computed.
