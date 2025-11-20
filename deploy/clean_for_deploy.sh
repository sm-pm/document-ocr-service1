#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

DRY_RUN=1
if [[ ${1:-} == "--yes" ]]; then
  DRY_RUN=0
fi

ARCHIVE_DIR="$ROOT_DIR/deploy/redundant_archive"
mkdir -p "$ARCHIVE_DIR"

PATTERNS=(
  "venv"
  ".git"
  ".github"
  ".vscode"
  "__pycache__"
  "*.pyc"
  "tests"
  "tox.ini"
  "pytest.ini"
  "*.ipynb"
  "data/processed"
  "temp"
  "logs"
  "e2e_outputs_inproc"
  ".mypy_cache"
  ".DS_Store"
  "Thumbs.db"
  "*.log"
  "coverage"
)

echo "Cleaning for deploy (dry-run=${DRY_RUN}):"
echo
COUNT=0
for p in "${PATTERNS[@]}"; do
  # use globbing
  matches=( $(eval echo $p) )
  for m in "${matches[@]}"; do
    # skip if pattern expands to itself
    if [[ ! -e "$m" ]]; then
      continue
    fi
    printf "- %s\n" "$m"
    COUNT=$((COUNT+1))
    if [[ $DRY_RUN -eq 0 ]]; then
      # move to archive (preserve path)
      dest="$ARCHIVE_DIR/$(basename "$m")"
      echo "  -> archiving to $dest"
      mv "$m" "$dest"
    fi
  done
done

if [[ $COUNT -eq 0 ]]; then
  echo "No redundant files found for the patterns above."
else
  echo
  echo "$COUNT items listed above."
  if [[ $DRY_RUN -eq 1 ]]; then
    echo "Run 'deploy/clean_for_deploy.sh --yes' to archive these files into deploy/redundant_archive/."
  else
    echo "Files moved to deploy/redundant_archive/. Review and delete when ready."
  fi
fi
