#!/usr/bin/env bash
# Network Future LK launcher.
#
#   ./run.sh            start the app (sets up the Python environment the first time)
#   ./run.sh setup      create .venv and install everything in requirements.txt
#   ./run.sh forecast   refresh the app's forecasts from the saved models, then start the app
#   ./run.sh train      insights + training + time series + forecasts (needs data/processed/)
#   ./run.sh all        full rebuild: download data, build the dataset, train, forecast
#   ./run.sh help       show this list
#
# Set PORT to change the app's port (default 8501), e.g.  PORT=8601 ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

VENV=.venv
PY="$VENV/bin/python"
PORT="${PORT:-8501}"

say() { printf '\n== %s\n' "$*"; }

make_venv() {
    if [ ! -x "$PY" ]; then
        say "Creating the Python environment in $VENV"
        if command -v uv >/dev/null 2>&1; then
            uv venv -q --python 3.14 "$VENV" || uv venv -q "$VENV"
        else
            python3 -m venv "$VENV"
        fi
    fi
}

install() {  # install a requirements file into the venv
    say "Installing packages from $1"
    if command -v uv >/dev/null 2>&1; then
        uv pip install -q --python "$PY" -r "$1"
    else
        "$PY" -m pip install -q --upgrade pip
        "$PY" -m pip install -q -r "$1"
    fi
}

need_app() {  # light setup: only what the app needs
    make_venv
    "$PY" -c "import streamlit, pandas, plotly, pyarrow, numpy" 2>/dev/null || install app/requirements.txt
}

need_full() {  # everything: data collection, training, app
    make_venv
    "$PY" -c "import streamlit, pandas, plotly, pyarrow, numpy, sklearn, lightgbm, catboost, optuna, scipy, shapely, mercantile, matplotlib" \
        2>/dev/null || install requirements.txt
}

step() {  # run one pipeline script
    say "python src/$1"
    "$PY" "src/$1"
}

start_app() {
    say "Starting Network Future LK at http://localhost:$PORT  (press Ctrl+C to stop)"
    exec "$PY" -m streamlit run app/streamlit_app.py --server.port "$PORT"
}

case "${1:-app}" in
    app)
        need_app
        start_app
        ;;
    setup)
        need_full
        say "Ready. Start the app with ./run.sh"
        ;;
    forecast)
        need_full
        step forecast.py
        start_app
        ;;
    train)
        need_full
        step insights.py
        step train.py
        step town_centres.py
        step time_series.py
        step forecast.py
        say "Done. Start the app with ./run.sh"
        ;;
    all)
        need_full
        step collect_ookla.py
        step collect_context.py
        step build_panel.py
        step insights.py
        step train.py
        step town_centres.py
        step time_series.py
        step forecast.py
        say "Done. Start the app with ./run.sh"
        ;;
    help|-h|--help)
        sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
        ;;
    *)
        echo "Unknown command: $1"
        sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac
