#!/bin/bash

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
DATASETS_LIST="${DATASETS_LIST:-$BASE_DIR/data/datasets_list}"

SCRIPT="$BASE_DIR/parameters_experiment.py"

method="${METHOD:-paa}"
win_ratio="${WIN_RATIO:-0.2}"
alpha="${ALPHA:-2}"
filter_ratio="${FILTER_RATIO:-0.5}"
PYTHON_BIN="${PYTHON_BIN:-}"

if [ -z "$PYTHON_BIN" ]; then
    if [ -x "$BASE_DIR/../venv/bin/python" ]; then
        PYTHON_BIN="$BASE_DIR/../venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON_BIN"
    exit 1
fi

MAX_JOBS="${MAX_JOBS:-2}"

RUN_DIR="$BASE_DIR/method=$method/win_ratio=$win_ratio/filter_ratio=$filter_ratio/runs"
LOG_DIR="$RUN_DIR/logs"
DONE_DIR="$RUN_DIR/done"
FAILED_DIR="$RUN_DIR/failed"
RESULTS_ROOT="$BASE_DIR/Resultats/method=$method/win_ratio=$win_ratio/filter_ratio=$filter_ratio/alpha=$alpha"
MODELS_ROOT="$BASE_DIR/saved_models/method=$method/win_ratio=$win_ratio/filter_ratio=$filter_ratio/alpha=$alpha"

mkdir -p "$LOG_DIR" "$DONE_DIR" "$FAILED_DIR"

if [ ! -f "$DATASETS_LIST" ]; then
    echo "Dataset list not found: $DATASETS_LIST"
    exit 1
fi

echo "Running with METHOD=$method WIN_RATIO=$win_ratio ALPHA=$alpha FILTER_RATIO=$filter_ratio MAX_JOBS=$MAX_JOBS"
echo "Python: $PYTHON_BIN"
echo "Dataset list: $DATASETS_LIST"
echo "Run directory: $RUN_DIR"

launched_count=0
skipped_count=0
stale_count=0

while IFS= read -r dataset || [ -n "$dataset" ]; do
    dataset="${dataset%%#*}"
    dataset="$(echo "$dataset" | xargs)"

    if [ -z "$dataset" ]; then
        continue
    fi

    done_marker="$DONE_DIR/$dataset"
    if [ -f "$done_marker" ]; then
        metrics_file="$RESULTS_ROOT/$dataset/metrics.csv"
        sax_model="$MODELS_ROOT/$dataset/SAXVSM.pkl"
        alsax_model="$MODELS_ROOT/$dataset/ALSAXVSM.pkl"

        if [ -f "$metrics_file" ] && [ -f "$sax_model" ] && [ -f "$alsax_model" ]; then
            echo "$dataset already done, skipping."
            skipped_count=$((skipped_count + 1))
            continue
        fi

        echo "$dataset had a stale done marker (missing outputs), relaunching."
        rm -f "$done_marker"
        stale_count=$((stale_count + 1))
    fi

    echo "Launching $dataset ..."
    launched_count=$((launched_count + 1))

    (
        "$PYTHON_BIN" "$SCRIPT" --dataset "$dataset" --method "$method" --win_ratio "$win_ratio" --alpha "$alpha" --filter_ratio "$filter_ratio" \
        > "$LOG_DIR/$dataset.out" \
        2> "$LOG_DIR/$dataset.err"

        if [ $? -eq 0 ]; then
            touch "$DONE_DIR/$dataset"
            rm -f "$FAILED_DIR/$dataset"
            echo "$dataset DONE"
        else
            touch "$FAILED_DIR/$dataset"
            echo "$dataset FAILED"
        fi
    ) &

    while [ "$(jobs -r | wc -l)" -ge "$MAX_JOBS" ]; do
        sleep 1
    done
done < "$DATASETS_LIST"

wait
echo "Summary: launched=$launched_count skipped_done=$skipped_count stale_markers=$stale_count"
echo "All jobs finished."
