"""Build the 4-class cohort from SVD's summary.csv and check which sessions have a sentence recording.

    python -m prep.build_cohort --audio_root ../svd
    python -m prep.build_cohort --audio_root ../svd --mode sole --out splits/cohort_sole.csv

Labels (see data/labels.py):
    NP  AufnahmeTyp == 'n'
    HD / LA / RP  the label appears in the comma-separated `Pathologien` column.
--mode cooccur (default, matches Walter et al.'s counts) keeps sessions that also have other,
non-target pathologies; --mode sole keeps only sessions whose single pathology is the target.
Sessions carrying 2+ target labels are always dropped (their class is ambiguous).

The audio file of every session is found by searching --audio_root recursively for the file name
given by --pattern ({session_id} is replaced). Paths in the output are relative to --audio_root.
"""
import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from data.labels import CLASSES, PATHOLOGY_TAGS

REQUIRED = ["AufnahmeID", "AufnahmeTyp", "SprecherID", "Geschlecht", "Pathologien"]
WALTER = {"NP": 634, "HD": 212, "LA": 140, "RP": 213}


def find_summary(path):
    if path:
        return Path(path)
    try:
        from importlib.resources import files
        p = files("sbvoicedb").joinpath("summary.csv")
        if p.is_file():
            return Path(str(p))
    except Exception:
        pass
    sys.exit("summary.csv not found: pip install sbvoicedb, or pass --summary /path/to/summary.csv")


def read_summary(path):
    last_err = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, sep=None, engine="python", encoding=enc, dtype=str, keep_default_na=False)
            df.columns = [c.strip() for c in df.columns]
            missing = [c for c in REQUIRED if c not in df.columns]
            if missing:
                raise ValueError("missing columns {} (found {})".format(missing, list(df.columns)))
            return df
        except UnicodeDecodeError as e:
            last_err = e
    raise last_err


def clean_id(x):
    x = str(x).strip()
    try:
        return str(int(float(x)))
    except ValueError:
        return x


def age_years(rec_date, birth_date):
    try:
        r = pd.to_datetime(rec_date, errors="coerce", format="mixed", dayfirst=True)
        b = pd.to_datetime(birth_date, errors="coerce", format="mixed", dayfirst=True)
    except (TypeError, ValueError):
        r = pd.to_datetime(rec_date, errors="coerce", dayfirst=True)
        b = pd.to_datetime(birth_date, errors="coerce", dayfirst=True)
    return ((r - b).dt.days / 365.25).round(1)


def index_audio(root):
    """file name -> list of paths, for every file under root"""
    index = defaultdict(list)
    for p in Path(root).rglob("*"):
        if p.is_file():
            index[p.name].append(p)
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="", help="path to summary.csv (default: the copy inside sbvoicedb)")
    ap.add_argument("--audio_root", required=True, help="folder with the SVD audio (searched recursively)")
    ap.add_argument("--pattern", default="{session_id}-phrase.wav", help="file name of the sentence recording")
    ap.add_argument("--mode", choices=["cooccur", "sole"], default="cooccur")
    ap.add_argument("--out", default="splits/cohort.csv")
    ap.add_argument("--require_all", action="store_true", help="fail if any cohort session has no audio file")
    args = ap.parse_args()

    summary = find_summary(args.summary)
    df = read_summary(summary)
    print("summary.csv: {} ({} sessions, {} speakers)".format(summary, len(df), df["SprecherID"].nunique()))

    # ---- labels -------------------------------------------------------------------------------
    near_miss = Counter()
    rows, dropped = [], Counter()
    for _, r in df.iterrows():
        typ = r["AufnahmeTyp"].strip().lower()
        tokens = [t.strip() for t in r["Pathologien"].split(",") if t.strip()]
        targets = sorted({PATHOLOGY_TAGS[t] for t in tokens if t in PATHOLOGY_TAGS})
        for t in tokens:
            if t not in PATHOLOGY_TAGS and any(k in t.lower() for k in ("dysphonie", "laryngitis", "rekurrens")):
                near_miss[t] += 1

        if typ == "n":
            if tokens:
                dropped["healthy session with a pathology listed"] += 1
                continue
            label, sole = 0, True
        elif typ == "p":
            if len(targets) == 0:
                dropped["other pathology only"] += 1
                continue
            if len(targets) > 1:
                dropped["2+ target labels"] += 1
                continue
            label, sole = targets[0], len(tokens) == 1
        else:
            dropped["unknown AufnahmeTyp '{}'".format(typ)] += 1
            continue
        if args.mode == "sole" and not sole:
            dropped["co-occurring pathology (mode=sole)"] += 1
            continue
        rows.append({
            "session_id": clean_id(r["AufnahmeID"]),
            "speaker_id": clean_id(r["SprecherID"]),
            "label": label,
            "class": CLASSES[label],
            "sex": {"w": "F", "m": "M"}.get(r["Geschlecht"].strip().lower(), "?"),
            "sole": sole,
            "pathologies": ",".join(tokens),
            "_rec": r.get("AufnahmeDatum", ""),
            "_birth": r.get("Geburtsdatum", ""),
        })
    co = pd.DataFrame(rows)
    co["age"] = age_years(co.pop("_rec"), co.pop("_birth"))
    if co["session_id"].duplicated().any():
        sys.exit("duplicated AufnahmeID in summary.csv: {}".format(co.loc[co.session_id.duplicated(), "session_id"].tolist()))

    print("\nDropped from the label stage:")
    for k, v in dropped.most_common():
        print("  {:45s} {}".format(k, v))
    if near_miss:
        print("\nWARNING: tokens that look like a target label but do not match it exactly (not used):")
        for k, v in near_miss.most_common():
            print("  {:45s} {}".format(repr(k), v))

    # ---- audio --------------------------------------------------------------------------------
    print("\nIndexing audio under {} ...".format(args.audio_root))
    index = index_audio(args.audio_root)
    lower_index = defaultdict(list)
    for name, paths in index.items():
        lower_index[name.lower()].extend(paths)
    paths, missing = [], []
    for sid in co["session_id"]:
        name = args.pattern.format(session_id=sid)
        hits = index.get(name) or lower_index.get(name.lower(), [])
        if len(hits) > 1:
            sys.exit("{} found {} times: {}".format(name, len(hits), [str(h) for h in hits]))
        if not hits:
            missing.append(sid)
            paths.append("")
        else:
            paths.append(os.path.relpath(hits[0], args.audio_root))
    co["audio"] = paths
    if missing:
        miss = co[co.session_id.isin(missing)]
        print("\n{} cohort sessions have no file matching '{}' (per class: {})".format(
            len(missing), args.pattern, miss["class"].value_counts().to_dict()))
        print("  e.g. {}".format(missing[:10]))
        if args.require_all:
            sys.exit("--require_all set: stopping")
        if len(missing) == len(co):
            sys.exit("No audio found at all: check --audio_root and --pattern")
        co = co[co.audio != ""].reset_index(drop=True)

    # ---- report -------------------------------------------------------------------------------
    print("\nCohort (mode={}): {} sessions, {} speakers".format(args.mode, len(co), co.speaker_id.nunique()))
    table = pd.crosstab(co["class"], co["sex"], margins=True).reindex(CLASSES + ["All"])
    table["Walter"] = [WALTER.get(c, "") for c in CLASSES] + [sum(WALTER.values())]
    table["sole"] = co.groupby("class")["sole"].sum().reindex(CLASSES).tolist() + [int(co.sole.sum())]
    table["age_mean"] = co.groupby("class")["age"].mean().round(1).reindex(CLASSES).tolist() + [round(co.age.mean(), 1)]
    print(table.to_string())
    multi = co.groupby("speaker_id").size()
    print("Speakers with more than one session: {}".format(int((multi > 1).sum())))
    mixed = co.groupby("speaker_id")["label"].nunique()
    print("Speakers whose sessions have different classes: {}".format(int((mixed > 1).sum())))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    co.to_csv(args.out, index=False)
    print("\nWrote {}".format(args.out))


if __name__ == "__main__":
    main()
