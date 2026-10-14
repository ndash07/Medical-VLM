#!/usr/bin/env bash
set -euo pipefail
cd /home/researcher/path1_dev120_refit_v1_20261010/workspace
python=/home/researcher/path1_spark_execution_v1/venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH=/home/researcher/path1_spark_execution_v1/profile_site_v1
"$python" -m pytest tests/test_path1_dev120_refit.py -q
"$python" -u scripts/run_path1_dev120_refit_v1.py prepare
"$python" -u -X faulthandler scripts/run_path1_dev120_refit_v1.py fit
exec "$python" -u -X faulthandler scripts/run_path1_dev120_refit_v1.py run
