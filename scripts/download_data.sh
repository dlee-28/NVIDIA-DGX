#!/usr/bin/env bash
# Fetch the WM-811K wafer map dataset.
#
# The dataset is not redistributed in this repo. It is most commonly
# obtained from Kaggle:
#   https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map
#
# This script uses the Kaggle CLI (`pip install kaggle`, with a configured
# ~/.kaggle/kaggle.json API token) to download and unpack it into
# data/raw/LSWMD.pkl.
set -euo pipefail

DEST_DIR="data/raw"
mkdir -p "${DEST_DIR}"

if ! command -v kaggle &> /dev/null; then
  echo "Kaggle CLI not found. Install it with: pip install kaggle"
  echo "Then place your API token at ~/.kaggle/kaggle.json"
  exit 1
fi

echo "Downloading WM-811K dataset to ${DEST_DIR}..."
kaggle datasets download -d qingyi/wm811k-wafer-map -p "${DEST_DIR}" --unzip

echo "Done. Expecting ${DEST_DIR}/LSWMD.pkl"
ls -lh "${DEST_DIR}"
