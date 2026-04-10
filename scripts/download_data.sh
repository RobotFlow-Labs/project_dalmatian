#!/bin/bash
# DALMATIAN dataset gate and asset inspection.
set -euo pipefail

SHARED="/Volumes/AIFlowDev/RobotFlowLabs/datasets"
GATE="${DALMATIAN_DOWNLOAD_GATE:-closed}"

check_dataset() {
    local name="$1"
    local path="${SHARED}/${name}"
    if [ -e "${path}" ]; then
        printf "%-16s FOUND  %s\n" "${name}" "${path}"
    else
        printf "%-16s MISSING %s\n" "${name}" "${path}"
    fi
}

echo "Checking DALMATIAN datasets at ${SHARED}..."
if [ ! -d "${SHARED}" ]; then
    echo "WARNING: Shared volume not mounted at ${SHARED}"
    echo "Mount the external drive first, or set DATASET_DIR env var"
    exit 1
fi

check_dataset "VisDrone"
check_dataset "UAVDT"
check_dataset "DroneVehicle"
check_dataset "SeaDronesSee"
check_dataset "MegaUAV"

echo
echo "Download gate: ${GATE}"
if [ "${GATE}" != "open" ]; then
    echo "Gate is closed. No downloads will be attempted."
    echo "Open with: DALMATIAN_DOWNLOAD_GATE=open bash scripts/download_data.sh"
    exit 0
fi

echo "Gate is open, but DALMATIAN intentionally does not guess download URLs."
echo "Use the verified public entry points:"
echo "- VisDrone: https://github.com/VisDrone/VisDrone-Dataset"
echo "- UAVDT: https://sites.google.com/view/dataset-uavdt/"
echo "The internal 1.8M dataset must be provisioned by the shared storage workflow."
