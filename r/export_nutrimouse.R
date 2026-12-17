# Export the Nutrimouse assay pair used by the benchmark.
# From repository root: Rscript benchmarks/export_nutrimouse.R
# Prerequisite: R CCA package 1.2.2.

if (!nzchar(Sys.getenv("TZ"))) Sys.setenv(TZ = "UTC")

if (dir.exists(".r-library")) {
    .libPaths(c(normalizePath(".r-library"), .libPaths()))
}

if (!requireNamespace("CCA", quietly = TRUE)) {
    stop("Install the R CCA package first: install.packages('CCA')")
}
if (as.character(utils::packageVersion("CCA")) != "1.2.2") {
    stop("This export targets CCA 1.2.2; review conventions before changing version")
}

data("nutrimouse", package = "CCA")
raw <- "data/raw/nutrimouse"
dir.create(raw, recursive = TRUE, showWarnings = FALSE)
x <- as.matrix(nutrimouse$gene)
y <- as.matrix(nutrimouse$lipid)
utils::write.table(x, file.path(raw, "gene.csv"), sep = ",", row.names = FALSE,
                   col.names = FALSE)
utils::write.table(y, file.path(raw, "lipid.csv"), sep = ",", row.names = FALSE,
                   col.names = FALSE)
utils::write.csv(data.frame(row_index = seq_len(nrow(x)) - 1L,
                            row_name = rownames(x), diet = nutrimouse$diet,
                            genotype = nutrimouse$genotype),
                 file.path(raw, "metadata.csv"), row.names = FALSE)
cat("Nutrimouse exported: ", nrow(x), " x (", ncol(x), ", ", ncol(y), ")\n", sep = "")
