$ErrorActionPreference = "Stop"

python scripts/audit_outputs.py
python -m unittest discover -s tests -v

Write-Host "All package checks passed."
