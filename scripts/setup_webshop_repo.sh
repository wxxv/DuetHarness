#!/bin/bash
# Fetch the official WebShop repository, point it at the full dataset, and link
# its search-engine directories into data/webshop/ so no large artefact ends up
# inside the third-party checkout.
set -eo pipefail

WEBSHOP_COMMIT=64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TARGET=${1:-$ROOT/third_party/WebShop}
DATA=$ROOT/data/webshop

if [ -d "$TARGET/.git" ]; then
  echo "[skip] $TARGET already cloned"
else
  git clone https://github.com/princeton-nlp/WebShop.git "$TARGET"
fi

git -C "$TARGET" checkout --quiet "$WEBSHOP_COMMIT"
git -C "$TARGET" checkout --quiet -- web_agent_site
# Full-dataset paths + gym -> gymnasium (gym does not install on Python 3.12).
git -C "$TARGET" apply "$ROOT/patches/webshop.patch"
echo "[done] WebShop at $WEBSHOP_COMMIT, patched for full dataset + Python 3.12"

# Raw data: the repo expects data/<file>.json next to web_agent_site/
mkdir -p "$TARGET/data"
for f in items_shuffle.json items_ins_v2.json items_human_ins.json; do
  ln -sfn "$DATA/raw/$f" "$TARGET/data/$f"
done

# Search engine artefacts live under data/webshop/search_engine/
mkdir -p "$DATA/search_engine"/{resources,resources_100,indexes,indexes_100}
for d in resources resources_100 indexes indexes_100; do
  rm -rf "$TARGET/search_engine/$d"
  ln -sfn "$DATA/search_engine/$d" "$TARGET/search_engine/$d"
done
echo "[done] data + search_engine directories linked into $DATA"
