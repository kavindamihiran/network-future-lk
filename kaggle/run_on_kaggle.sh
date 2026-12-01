#!/usr/bin/env bash
# Train the models on Kaggle instead of this computer.
#
#   KAGGLE_API_TOKEN=... ./kaggle/run_on_kaggle.sh
#
# 1. uploads src/*.py and the processed data as the private dataset <user>/network-future-lk-inputs
# 2. pushes and runs the private kernel <user>/network-future-lk-training (kaggle/kernel/run_training.py)
# 3. waits for it to finish and downloads models/ and report/ into this project
# The API token is only read from the environment; it is never written to a file.
set -euo pipefail
cd "$(dirname "$0")/.."

KAGGLE=".venv/bin/kaggle"
USER_NAME="${KAGGLE_USER:-kavindamihiran}"
INPUTS="$USER_NAME/network-future-lk-inputs"
KERNEL="$USER_NAME/network-future-lk-training"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

[ -n "${KAGGLE_API_TOKEN:-}" ] || { echo "Set KAGGLE_API_TOKEN first"; exit 1; }

echo "== 1. Uploading code and data to $INPUTS"
mkdir -p "$STAGE/inputs" "$STAGE/kernel" "$STAGE/out"
cp src/*.py "$STAGE/inputs/"
cp data/processed/network_future_lk.parquet data/processed/areas_all.parquet "$STAGE/inputs/"
cat > "$STAGE/inputs/dataset-metadata.json" <<EOF
{"id": "$INPUTS", "title": "Network Future LK training inputs", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}
EOF
if "$KAGGLE" datasets status "$INPUTS" >/dev/null 2>&1; then
    "$KAGGLE" datasets version -p "$STAGE/inputs" -m "code and data $(git rev-parse --short HEAD)" -q
else
    "$KAGGLE" datasets create -p "$STAGE/inputs" -q
fi
until [ "$("$KAGGLE" datasets status "$INPUTS" 2>/dev/null | tail -1)" = "ready" ]; do sleep 10; done

echo "== 2. Pushing and running kernel $KERNEL"
cp kaggle/kernel/run_training.py "$STAGE/kernel/"
cat > "$STAGE/kernel/kernel-metadata.json" <<EOF
{"id": "$KERNEL", "title": "network-future-lk-training", "code_file": "run_training.py",
 "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": false,
 "enable_internet": true, "dataset_sources": ["$INPUTS"], "competition_sources": [], "kernel_sources": []}
EOF
"$KAGGLE" kernels push -p "$STAGE/kernel"

echo "== 3. Waiting for the run to finish (training takes about 20-40 minutes)"
while true; do
    st="$("$KAGGLE" kernels status "$KERNEL" 2>&1 | tail -1)"
    echo "   $(date +%H:%M) $st"
    case "$st" in
        *COMPLETE*|*complete*) break ;;
        *ERROR*|*error*|*CANCEL*|*cancel*) echo "Kernel failed; see its log on kaggle.com"; \
            "$KAGGLE" kernels output "$KERNEL" -p "$STAGE/out" -q || true; tail -50 "$STAGE/out"/*.log 2>/dev/null || true; exit 1 ;;
    esac
    sleep 60
done

echo "== 4. Downloading models/ and report/"
"$KAGGLE" kernels output "$KERNEL" -p "$STAGE/out" -q
cp -r "$STAGE/out/models/." models/
cp -r "$STAGE/out/report/." report/
tail -40 "$STAGE/out"/*.log 2>/dev/null || true
echo "Done. Next: python src/forecast.py  (or ./run.sh forecast)"
