#!/bin/bash
# Build the Anserini/Lucene BM25 indexes WebShop's search bar queries.
# Index flags follow search_engine/run_indexing.sh; only --threads differs
# (thread count affects build time, not the resulting index).
set -eo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SEARCH_DIR=$ROOT/data/webshop/search_engine
THREADS=${THREADS:-16}

build_index () {
  local name=$1
  echo "[index] $name"
  rm -rf "$SEARCH_DIR/indexes${name:+_$name}"
  python -m pyserini.index.lucene \
    --collection JsonCollection \
    --input "$SEARCH_DIR/resources${name:+_$name}" \
    --index "$SEARCH_DIR/indexes${name:+_$name}" \
    --generator DefaultLuceneDocumentGenerator \
    --threads "$THREADS" \
    --storePositions --storeDocvectors --storeRaw
}

build_index 100
build_index ""

du -sh "$SEARCH_DIR"/indexes*
