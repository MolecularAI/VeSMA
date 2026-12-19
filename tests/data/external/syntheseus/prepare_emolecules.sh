#!/usr/bin/env bash
# Download the syntheseus eMolecules building-block inventory and extract plain SMILES.
#
# Provenance:
#   - Dataset: Syntheseus retro star benchmark data (Chen et al. 2020; Maziarz et al. 2025)
#   - Figshare DOI: 10.6084/m9.figshare.25376728.v1 (MIT license)
#   - Upstream file: ORIGINAL-inventory.csv.gz (23,081,629 building blocks, ~273 MB compressed)
#   - CSV schema: header `,mol,idx`, with the building-block SMILES in column 2 (`mol`).
#
# Outputs (both gitignored, never vendored):
#   raw/emolecules-inventory.csv.gz   raw upstream gzipped CSV (skipped if already present)
#   processed/emolecules.smi.gz       one SMILES per line, no canonicalization or dedup
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
url="https://ndownloader.figshare.com/files/44956075"
raw="${here}/raw/emolecules-inventory.csv.gz"
out="${here}/processed/emolecules.smi.gz"

mkdir -p "${here}/raw" "${here}/processed"

if [[ ! -f "${raw}" ]]; then
    echo "downloading ${url} -> ${raw}"
    curl -fsSL "${url}" -o "${raw}.tmp"
    mv "${raw}.tmp" "${raw}"
fi

echo "extracting SMILES ${raw} -> ${out}"
gzip -dc "${raw}" | tail -n +2 | cut -d, -f2 | gzip -c > "${out}.tmp"
mv "${out}.tmp" "${out}"

echo "wrote ${out}"
