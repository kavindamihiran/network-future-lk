#!/usr/bin/env bash
# Retrain the models and refresh the next-year forecast when the Kaggle dataset changes.
#
#   ./kaggle/auto_update.sh          retrain only if the data changed
#   FORCE=1 ./kaggle/auto_update.sh  retrain anyway
#
# 1. finds the newest version of the public Kaggle dataset and downloads it (no Kaggle account or token needed);
#    the dataset must contain areas_all.parquet, from src/build_panel.py.
#    The plain download link can serve an older version for a while after an upload, so the newest version is
#    found by number, starting from the last one seen (kept in data/kaggle_dataset.version).
# 2. stops if areas_all.parquet is the same as last time (its hash is kept in data/kaggle_dataset.sha256)
# 3. rebuilds the labelled dataset from it, retrains, and writes the new forecast into app/data/
# .github/workflows/retrain.yml runs this every week and commits the results, which redeploys the app.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python}"
BASE="https://www.kaggle.com/api/v1/datasets/download/kavindamihiran/network-future-lk"
STAMP=data/kaggle_dataset.sha256
VERSION_FILE=data/kaggle_dataset.version
DL=data/kaggle

changed() { [ -n "${GITHUB_OUTPUT:-}" ] && echo "changed=$1" >> "$GITHUB_OUTPUT"; true; }

exists() {  # does dataset version $1 exist? (fetches one byte)
    curl -fsSL -r 0-0 -o /dev/null "$BASE?datasetVersionNumber=$1" 2>/dev/null
}

if [ -n "${DATA_URL:-}" ]; then   # for testing: a fixed zip instead of Kaggle
    URL="$DATA_URL"; version=""
else
    version="$(cat "$VERSION_FILE" 2>/dev/null || echo 1)"
    until exists "$version"; do   # skip deleted versions
        version=$((version + 1))
        [ "$version" -le 200 ] || { echo "no version of the Kaggle dataset found"; exit 1; }
    done
    while exists $((version + 1)); do version=$((version + 1)); done
    URL="$BASE?datasetVersionNumber=$version"
fi
echo "== Downloading $URL"
rm -rf "$DL" && mkdir -p "$DL"
curl -fsSL -o "$DL/dataset.zip" "$URL"
unzip -q -o "$DL/dataset.zip" -d "$DL"
[ -f "$DL/areas_all.parquet" ] || { echo "areas_all.parquet is not in the Kaggle dataset; add it there first"; exit 1; }

new="$(sha256sum "$DL/areas_all.parquet" | cut -d' ' -f1)"
if [ "${FORCE:-0}" != 1 ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$new" ]; then
    echo "== No new data; nothing to do"
    changed false
    exit 0
fi

echo "== New data: rebuilding the labelled dataset"
mkdir -p data/processed
cp "$DL/areas_all.parquet" data/processed/areas_all.parquet
"$PY" - <<'EOF'
import pandas as pd
df = pd.read_parquet("data/processed/areas_all.parquet")
panel = df[df["labelled"]].drop(columns="labelled")   # same as src/build_panel.py
panel.to_parquet("data/processed/network_future_lk.parquet", index=False)
print(f"all quarters t=0..{df.t.max()}, labelled rows {len(panel)} (t=0..{panel.t.max()})")
EOF
rm -f data/processed/ts_*_fits*.parquet   # time-series fits are cached per quarter; refit on the new data

for s in insights train town_centres time_series forecast; do
    echo "== python src/$s.py"
    "$PY" "src/$s.py"
done

echo "$new" > "$STAMP"
[ -n "$version" ] && echo "$version" > "$VERSION_FILE"
changed true
echo "== Done: models/, report/ and app/data/ are updated"
