#!/usr/bin/env bash
# One-time setup of this project inside WSL (Ubuntu).
#
#   bash setup_wsl.sh
#
# Creates the working folders, a virtual environment, and fetches the data.
# Run it from inside the cloned repo (e.g. ~/Kaggle/kaggle-credit-card-fraud).
set -euo pipefail
cd "$(dirname "$0")"

# Earlier runs on the Windows side: data and cached predictions are copied from
# here if the folder exists, so the four blend2 models need no retraining.
WIN_PROJECT="${WIN_PROJECT:-/mnt/c/Users/JCK/Documents/python project/kaggle-fraud}"

mkdir -p data data_orig preds models

# ---- python environment
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# ---- re-use files from the Windows project, if it is there
if [ -d "$WIN_PROJECT" ]; then
    echo "Copying data and cached predictions from: $WIN_PROJECT"
    for d in data data_orig preds models; do
        if [ -d "$WIN_PROJECT/$d" ]; then
            cp -rn "$WIN_PROJECT/$d/." "$d/"
        fi
    done
fi

# ---- otherwise download with the Kaggle API
if [ ! -f data/train.csv ]; then
    if [ -f "$HOME/.kaggle/kaggle.json" ] || [ -n "${KAGGLE_KEY:-}" ]; then
        kaggle competitions download -c playground-series-s6e11 -p data
        python -c "import zipfile, glob; [zipfile.ZipFile(z).extractall('data') for z in glob.glob('data/*.zip')]"
    else
        echo "No data/train.csv and no Kaggle API token in ~/.kaggle/kaggle.json - add one, then re-run."
    fi
fi
if ! ls data_orig/*.csv >/dev/null 2>&1; then
    if [ -f "$HOME/.kaggle/kaggle.json" ] || [ -n "${KAGGLE_KEY:-}" ]; then
        kaggle datasets download -d uditjain13/credit-card-fraud-detection-2026 -p data_orig
        python -c "import zipfile, glob; [zipfile.ZipFile(z).extractall('data_orig') for z in glob.glob('data_orig/*.zip')]"
    fi
fi

echo
echo "Folders:"
ls -d data data_orig preds models .venv
echo
echo "Next:  source .venv/bin/activate && python fraud_advance.py"
