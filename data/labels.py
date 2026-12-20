"""Class definitions shared by the prep scripts, training and evaluation.

The class index order is fixed here and used everywhere (logits, confusion matrices, fold files).
"""

# short code, used in tables and file columns
CLASSES = ["NP", "HD", "LA", "RP"]

CLASS_NAMES = [
    "nonpathological",
    "hyperfunctional dysphonia",
    "laryngitis",
    "recurrent laryngeal nerve paresis",
]

# exact labels as they appear in the `Pathologien` column of SVD's summary.csv
PATHOLOGY_TAGS = {
    "Hyperfunktionelle Dysphonie": 1,
    "Laryngitis": 2,
    "Rekurrensparese": 3,
}

NUM_CLASSES = len(CLASSES)
