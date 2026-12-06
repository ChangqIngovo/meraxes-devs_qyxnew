#!/bin/bash
# Run from the checked-out research branch on the Gadi login node.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
module load gcc/12.2.0 openmpi/4.1.4 fftw3/3.3.10-nci1 hdf5/1.12.2p gsl/2.7.1 python3/3.12.1
py=${IMF_PYTHON:-python3}
build=${IMF_BUILD:-"$repo/build/imf-sfe"}
binary="$build/bin/meraxes"
root=${IMF_CAMPAIGN:-"/scratch/qp00/$USER/imf-sfe-pilot"}
baseline=${IMF_BASELINE:-"/g/data/qp00/$USER/Results/Genesis_L210_N4320/Fiducial_0.0propscale/meraxes.hdf5"}
fid=${IMF_SSP_TABLE:-"$here/data/ssp_fiducial.h5"}
obs=("$here/data/observations.json")
case ${1:-prepare} in
  prepare)
    "$py" -c 'import numpy, scipy, h5py, matplotlib'
    [[ -r "$baseline" ]] || { echo "Set IMF_BASELINE to the existing Meraxes HDF5 or input.par"; exit 1; }
    if [[ -z ${IMF_SSP_TABLE:-} || ! -s "$fid" ]]; then
        IMF_SB99_CACHE="${IMF_SB99_CACHE:-$root/starburst99}" bash "$here/build_ssp.sh"
    fi
    git -C "$repo" submodule update --init --recursive
    cmake -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DHDF5_PREFER_PARALLEL=ON
    cmake --build "$build" --target meraxes -j4
    mkdir -p "$root"
    args=(--baseline "$baseline" --output "$root" --draws "${IMF_DRAWS:-1}" --grid-dim "${IMF_GRID_DIM:-512}")
    if [[ -n ${IMF_SIMULATION_DIR:-} ]]; then args+=(--simulation-dir "$IMF_SIMULATION_DIR"); fi
    if [[ -n ${IMF_RANGES:-} ]]; then args+=(--ranges "$IMF_RANGES")
    elif [[ ${IMF_DRAWS:-1} == 1 ]]; then args+=(--ranges "$here/pilot_ranges.json"); fi
    if [[ -n ${IMF_DESIGN_SEED:-} ]]; then args+=(--design-seed "$IMF_DESIGN_SEED"); fi
    if [[ -n ${IMF_GALAXY_SEED:-} ]]; then args+=(--galaxy-seed "$IMF_GALAXY_SEED"); fi
    tables=("$fid")
    if [[ ${IMF_BOTH_XRB:-1} == 1 && ${IMF_DRAWS:-1} != 1 ]] || [[ ${IMF_BOTH_XRB:-} == 1 ]]; then
        token=$(sha256sum "$fid" | cut -c1-12)
        alt="$root/ssp_constant_$token.h5"
        if [[ ! -s "$alt" ]]; then
            "$py" "$here/ssp.py" --stellar-grid "$fid" --xrb-response constant --output "$alt"
        fi
        tables+=("$alt")
    fi
    "$py" "$here/campaign.py" "${args[@]}" --ssp "${tables[@]}"
    ;;
  submit)
    args=()
    if [[ -n ${IMF_LIMIT:-} ]]; then args+=(--limit "$IMF_LIMIT"); fi
    if [[ -n ${IMF_STORAGE:-} ]]; then args+=(--storage "$IMF_STORAGE"); fi
    "$py" "$here/submit.py" "$root/grid.json" --binary "$binary" "${args[@]}"
    ;;
  fit)
    args=()
    if [[ ${IMF_HST:-0} == 1 ]]; then obs+=("$here/data/hst.json"); fi
    if [[ -n ${IMF_FORECAST_TRUTH:-} ]]; then
        args+=(--forecast "$here/data/ska_aa4_forecast.json" --truth "$IMF_FORECAST_TRUTH")
    fi
    if [[ -n ${IMF_INJECT:-} ]]; then args+=(--inject "$IMF_INJECT"); fi
    fit="$root/${IMF_FIT_NAME:-fit}"
    "$py" "$here/inference.py" --grid "$root/grid.json" --observations "${obs[@]}" --output "$fit" \
        --history-z 8 9 10 11 12 13 14 15 --sfe-proxy "${IMF_SFE_PROXY:-surviving}" "${args[@]}"
    "$py" "$here/report.py" --grid "$root/grid.json" --fit "$fit" --observations "${obs[@]}" --output "$fit/report"
    if [[ -n ${IMF_FORECAST_TRUTH:-} ]]; then
        "$py" "$here/report.py" --grid "$root/grid.json" --fit "$fit" --observations "${obs[@]}" \
            --experiment observed_uv_plus_forecast_ps --output "$fit/forecast-report"
    fi
    ;;
  *) echo "Usage: bash $0 {prepare|submit|fit}"; exit 2 ;;
esac
