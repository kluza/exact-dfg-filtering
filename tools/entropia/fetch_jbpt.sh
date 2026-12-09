#!/usr/bin/env bash
# Fetch the Entropia folder of jbpt at the pinned commit (sparse checkout, about 180 MB).
# usage: tools/entropia/fetch_jbpt.sh DEST   ->  DEST/codebase/jbpt-pm/entropia
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="${1:?usage: fetch_jbpt.sh DEST}"
repo=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['jbpt_repository'])" "$here/pinned.json")
commit=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['jbpt_commit'])" "$here/pinned.json")
mkdir -p "$dest"
cd "$dest"
if [ ! -d codebase/.git ]; then
  git clone --filter=blob:none --no-checkout "$repo" codebase
fi
cd codebase
git sparse-checkout set jbpt-pm/entropia
git checkout --quiet "$commit"
echo "$(pwd)/jbpt-pm/entropia at $(git rev-parse HEAD)"
