#!/usr/bin/env bash
# Download the MIMIC-IV Clinical Database Demo on FHIR (v2.1.0).
# Open access, ODbL license, ~50 MB uncompressed. No PhysioNet credentials needed.
# Usage (from the project root): bash scripts/download_data.sh
set -euo pipefail

BASE="https://physionet.org/files/mimic-iv-fhir-demo/2.1.0"
OUT="data/fhir"
mkdir -p "$OUT"

# Resource types this project uses
FILES="MimicPatient MimicObservationLabevents MimicCondition MimicMedicationRequest MimicMedication MimicEncounter"

for name in $FILES; do
  if [ -f "$OUT/$name.ndjson" ]; then
    echo "skip $name (already present)"
    continue
  fi
  echo "downloading $name"
  curl -fSL "$BASE/fhir/$name.ndjson.gz" -o "$OUT/$name.ndjson.gz"
  gunzip -f "$OUT/$name.ndjson.gz"
done

curl -fsSL "$BASE/LICENSE.txt" -o "$OUT/LICENSE.txt"
ls -lh "$OUT"
