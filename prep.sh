#!/bin/bash
# Data preparation, run once (CPU only, a few minutes). Paths are relative to the repo folder.
#   bash prep.sh
set -e
AUDIO_ROOT=${AUDIO_ROOT:-../svd}                     # folder with the SVD audio (searched recursively)
PATTERN=${PATTERN:-"{session_id}-phrase.wav"}         # sentence file name; {session_id} = AufnahmeID
H5=${H5:-../cache/svd_phrase_16k.h5}
SUMMARY=${SUMMARY:-}                                  # empty = the summary.csv bundled in sbvoicedb

python -m prep.build_cohort --summary "$SUMMARY" --audio_root "$AUDIO_ROOT" --pattern "$PATTERN" --out splits/cohort.csv
python -m prep.make_folds --cohort splits/cohort.csv --seed 1234
python -m prep.cache_audio --cohort splits/cohort.csv --audio_root "$AUDIO_ROOT" --out "$H5"
