#!/bin/bash
# Build the response table locally from the checksum-pinned STScI release.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=${IMF_PYTHON:-python3}
table=${IMF_SSP_TABLE:-"$here/data/ssp_fiducial.h5"}
cache=${IMF_SB99_CACHE:-"${XDG_CACHE_HOME:-$HOME/.cache}/meraxes/starburst99"}
mkdir -p "$cache" "$(dirname "$table")"
exec 8>"$cache/.generation.lock"
flock 8
inputs=$(cd "$here" && sha256sum ssp_stars.py ssp.py feedback.py data/lehmer24_xrb.csv tables/nomoto13_ccsn.csv | sha256sum | cut -d' ' -f1)
if [[ -s "$table" && -f "$table.inputs" && $(cat "$table.inputs") == "$inputs" ]]; then exit 0; fi
"$py" "$here/ssp_stars.py" --cache "$cache" --compiler "${IMF_FORTRAN:-gfortran}" \
    --jobs "${IMF_SB99_JOBS:-2}" --output "$cache/stellar_grid.h5"
"$py" "$here/ssp.py" --stellar-grid "$cache/stellar_grid.h5" --output "$table"
printf '%s\n' "$inputs" > "$table.inputs"
