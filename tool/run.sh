#!/bin/sh
# Variant caller entry point: run.sh <reads.bam> <ref.fa> <out.vcf> <threads>
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$SCRIPT_DIR/caller.py" "$@"
