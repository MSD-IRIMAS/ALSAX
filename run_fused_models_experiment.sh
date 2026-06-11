#!/bin/bash

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
DATASETS_LIST="${DATASETS_LIST:-$BASE_DIR/data/datasets_list}"

SCRIPT="$BASE_DIR/fused_models_experiment.py"
EXPERIMENT_DIR="$BASE_DIR/fused_models_experiment"
PYTHON_BIN="${PYTHON_BIN:-$BASE_DIR/../venv/bin/python}"

method="fra"
model_type="alsax"
filter_ratios="0.1,0.2,0.3,0.4,0.5,0.6"
win_ratio="0.2"
alpha="4"
min_models=1 

if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

mkdir -p "$EXPERIMENT_DIR/runs/logs" "$EXPERIMENT_DIR/runs/done" "$EXPERIMENT_DIR/runs/failed" "$EXPERIMENT_DIR/results"

if [ ! -f "$DATASETS_LIST" ]; then
    echo "Dataset list not found: $DATASETS_LIST"
    exit 1
fi

echo "Launching fused_models_experiment.py ..."
"$PYTHON_BIN" "$SCRIPT" \
    --datasets-list "$DATASETS_LIST" \
    --saved-models "$BASE_DIR/saved_models" \
    --output "$EXPERIMENT_DIR/results/fused_models_results.csv" \
    --fused-models-dir "$EXPERIMENT_DIR/saved_models" \
    --model-type "$model_type" \
    --method "$method" \
    --win-ratio "$win_ratio" \
    --alpha "$alpha" \
    --filter-ratios "$filter_ratios" \
    --min-models "$min_models" \
    > "$EXPERIMENT_DIR/runs/logs/fused_models_experiment.out" \
    2> "$EXPERIMENT_DIR/runs/logs/fused_models_experiment.err"

if [ $? -eq 0 ]; then
    touch "$EXPERIMENT_DIR/runs/done/fused_models_experiment"
    rm -f "$EXPERIMENT_DIR/runs/failed/fused_models_experiment"
    echo "fused_models_experiment DONE"
else
    touch "$EXPERIMENT_DIR/runs/failed/fused_models_experiment"
    echo "fused_models_experiment FAILED"
    exit 1
fi
