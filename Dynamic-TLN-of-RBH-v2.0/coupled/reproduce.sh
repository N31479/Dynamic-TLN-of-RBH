#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
task="${1:-verify}"
case "$task" in all) task=coupled;; qnm) task=modes;; esac
exec "${PYTHON:-python3}" reproduce.py --mode "$task"
