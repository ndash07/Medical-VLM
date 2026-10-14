#!/usr/bin/env bash
set -euo pipefail
# Invoke manually only after transfer/preflight; this file does not launch itself.
cd /home/researcher/path1_dev120_gpu_v2_20261011/workspace
task_python=/home/researcher/path1_spark_execution_v1/venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH=/home/researcher/path1_spark_execution_v1/profile_site_v1
"$task_python" -m pytest tests/test_dev120_prompt_selection_v1.py -q
case "${1:-}" in
  develop)
    exec "$task_python" -u -X faulthandler scripts/run_dev120_prompt_selection_v1.py develop
    ;;
  evaluate)
    [[ "${2:-}" =~ ^[a-f0-9]{64}$ ]] || { echo "Supply the locally selected prompt SHA-256"; exit 2; }
    exec "$task_python" -u -X faulthandler scripts/run_dev120_prompt_selection_v1.py evaluate --selection-sha256 "$2"
    ;;
  *)
    echo "Usage: bash scripts/launch_dev120_prompt_selection_v1.sh develop"
    echo "   or: bash scripts/launch_dev120_prompt_selection_v1.sh evaluate SELECTION_SHA256"
    exit 2
    ;;
esac
