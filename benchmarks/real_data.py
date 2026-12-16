"""Load paired real assays, retaining the published TCGA train/test split."""

import csv
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RealData:
    x: np.ndarray
    y: np.ndarray
    test: tuple | None = None
    audit: dict | None = None


def dataset_id(name):
    if name == 'Nutrimouse':
        return 'nutrimouse'
    if name.startswith('UCI '):
        return 'uci_multiple_features'
    if name.startswith('TCGA '):
        return 'tcga_breast'
    return name


def validate_split(train, test):
    """Reject non-paired, duplicated, nonfinite or overlapping subject sets."""
    for ids, x, y in (train, test):
        if x.ndim != 2 or y.ndim != 2 or len(ids) != len(x) or len(ids) != len(y):
            raise ValueError('Views must contain the same paired subjects')
        if len(set(ids)) != len(ids):
            raise ValueError('Subject IDs must be unique within each split')
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Every assay value must be finite')
    if set(train[0]) & set(test[0]):
        raise ValueError('Published train and test subjects overlap')
    if train[1].shape[1] != test[1].shape[1] or train[2].shape[1] != test[2].shape[1]:
        raise ValueError('Train and test feature counts differ')
    paired = np.vstack([np.column_stack(train[1:]), np.column_stack(test[1:])])
    if len(np.unique(paired, axis=0)) != len(paired):
        raise ValueError('Exact paired observations are duplicated across the dataset')


def load_tcga():
    """Read only the pinned data object, without installing mixOmics."""
    source = ROOT / 'data/raw/breast.TCGA.rda'
    manifest = json.loads((ROOT / 'data/sources.json').read_text())
    expected = next(r['sha256'] for r in manifest['artifacts']
                    if r['path'] == 'data/raw/breast.TCGA.rda')
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError('TCGA source checksum differs from pinned manifest')
    output = ROOT / 'research/cache/tcga_export'
    output.mkdir(parents=True, exist_ok=True)
    script = '''
args <- commandArgs(TRUE)
e <- new.env()
load(args[1], envir=e)
d <- e$breast.TCGA
for (split in c("train", "test")) {
    views <- d[[paste0("data.", split)]]
    stopifnot(identical(rownames(views$mrna), rownames(views$mirna)))
    for (view in c("mrna", "mirna")) {
        write.csv(views[[view]], file.path(args[2], paste0(split, "_", view, ".csv")),
                  row.names=TRUE)
    }
}
stopifnot(identical(colnames(d$data.train$mrna), colnames(d$data.test$mrna)),
          identical(colnames(d$data.train$mirna), colnames(d$data.test$mirna)))
'''
    subprocess.run(['Rscript', '-e', script, str(source), str(output)], check=True,
                   capture_output=True, text=True)

    def read(split, view):
        with (output / f'{split}_{view}.csv').open() as stream:
            rows = list(csv.reader(stream))[1:]
        return np.array([r[0] for r in rows]), np.asarray([r[1:] for r in rows], dtype=float)

    parts = []
    for split in ('train', 'test'):
        ids, x = read(split, 'mrna')
        y_ids, y = read(split, 'mirna')
        if not np.array_equal(ids, y_ids):
            raise ValueError('mRNA and miRNA subject order differs')
        parts.append((ids, x, y))
    train, test = parts
    validate_split(train, test)
    if (train[1].shape, train[2].shape, test[1].shape, test[2].shape) != (
            (150, 200), (150, 184), (70, 200), (70, 184)):
        raise ValueError('Pinned TCGA object dimensions differ from audited data')
    audit = {'source_sha256': actual, 'n_train': len(train[0]), 'n_test': len(test[0]),
             'p': 200, 'q': 184, 'train_ids': train[0].tolist(), 'test_ids': test[0].tolist(),
             'overlapping_subjects': 0, 'paired_duplicates': 0, 'nonfinite_values': 0,
             'labels_used': False,
             'limitation': 'Published normalised and filtered subset; upstream preprocessing is not refitted here.'}
    (output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    return RealData(train[1], train[2], (test[1], test[2]), audit)


def load_real():
    path = ROOT / 'data/raw/nutrimouse'
    nutri = RealData(np.loadtxt(path / 'gene.csv', delimiter=','),
                     np.loadtxt(path / 'lipid.csv', delimiter=','))
    return {'Nutrimouse': nutri, 'TCGA breast (mRNA-miRNA)': load_tcga()}
