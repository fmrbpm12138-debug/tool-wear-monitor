#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
python3 scripts/generate_demo_data.py
python3 scripts/train_phm2010.py
python3 app.py
