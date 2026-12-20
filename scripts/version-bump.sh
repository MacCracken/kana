#!/usr/bin/env bash
# Writes the version. VERSION is its only place: cyrius.cyml reads it, and the bundles' heads are written again from it.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "${1:?Usage: $0 <new-version>}" > VERSION
cyrius distlib --all > /dev/null 2>&1 || true   # exits 1 for the bundles that stand on the core; --check is the verdict
cyrius distlib --check
echo "Bumped to $1"
