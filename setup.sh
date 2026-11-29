#!/usr/bin/env bash
set -e

python -m pip install -r requirements.txt
python -m pip uninstall -y torchao

python -m pip install --force-reinstall "datasets==3.6.0"

echo "Setup completed"