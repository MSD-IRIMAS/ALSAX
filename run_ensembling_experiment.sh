#!/bin/bash

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
DATASETS_LIST="${DATASETS_LIST:-$BASE_DIR/data/datasets_list}"

SCRIPT="$BASE_DIR/ensembling_experiment.py"
EXPERIMENT_DIR="$BASE_DIR/ensembling_experiment"
PYTHON_BIN="${PYTHON_BIN:-$BASE_DIR/../venv/bin/python}"

method="${METHOD:-fra}"
win_ratio="${WIN_RATIO:-0.2}"
filter_ratio="${FILTER_RATIO:-0.1}"
alpha="${ALPHA:-4}"
strategy="${STRATEGY:-soft}"
sax_weight="${SAX_WEIGHT:-0.5}"
alsax_weight="${ALSAX_WEIGHT:-0.5}"

if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

mkdir -p "$EXPERIMENT_DIR/runs/logs" "$EXPERIMENT_DIR/runs/done" "$EXPERIMENT_DIR/runs/failed" "$EXPERIMENT_DIR/results"

if [ ! -f "$DATASETS_LIST" ]; then
    echo "Dataset list not found: $DATASETS_LIST"
    exit 1
fi

echo "Launching ensembling_experiment.py ..."
"$PYTHON_BIN" "$SCRIPT" \
    --method "$method" \
    --win-ratio "$win_ratio" \
    --filter-ratio "$filter_ratio" \
    --alpha "$alpha" \
    --datasets-list "$DATASETS_LIST" \
    --saved-models "$BASE_DIR/saved_models" \
    --strategy "$strategy" \
    --sax-weight "$sax_weight" \
    --alsax-weight "$alsax_weight" \
    > "$EXPERIMENT_DIR/runs/logs/ensembling_experiment.out" \
    2> "$EXPERIMENT_DIR/runs/logs/ensembling_experiment.err"

if [ $? -eq 0 ]; then
    touch "$EXPERIMENT_DIR/runs/done/ensembling_experiment"
    rm -f "$EXPERIMENT_DIR/runs/failed/ensembling_experiment"
    echo "ensembling_experiment DONE"
else
    touch "$EXPERIMENT_DIR/runs/failed/ensembling_experiment"
    echo "ensembling_experiment FAILED"
    exit 1
fi
