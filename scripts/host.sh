#!/usr/bin/env bash
# Shared by the installer and installed launcher. No CUDA context or secrets.
nano_gpu() {
    local gpu
    [[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] ||
        { echo 'Linux ARM64 required.' >&2; return 1; }
    gpu=$(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader) ||
        { echo 'Check nvidia-smi and the NVIDIA driver.' >&2; return 1; }
    gpu=${gpu%%$'\n'*}
    [[ $gpu =~ GB10,\ 12\.1,\ ([0-9]+)\. ]] ||
        { echo 'Expected NVIDIA GB10 (SM121).' >&2; return 1; }
    (( 10#${BASH_REMATCH[1]} >= 580 )) ||
        { echo 'CUDA 13 requires NVIDIA driver 580 or newer.' >&2; return 1; }
    echo "GPU: $gpu"
}

nano_memory() {
    local kib
    kib=$(awk '$1 == "MemAvailable:" {print $2; exit}' /proc/meminfo) || return 1
    [[ $kib =~ ^[0-9]{1,12}$ ]] ||
        { echo 'Cannot read available unified memory.' >&2; return 1; }
    echo "$((10#$kib / 1048576))"
}

# Round the GB10 fixed allocation and headroom up to 72 GiB. Allow for
# full K/V, DSA and snapshots per session, including lazy 270K allocations.
nano_required() {
    local profile=$1 count=$2
    if [[ $profile == 512k && $count =~ ^[2-4]$ ]]; then
        echo $((72 + 7 * count))
    elif [[ $profile == 270k && $count =~ ^[2-8]$ ]]; then
        echo $((72 + 4 * count))
    else
        echo 'Expected 270k with 2–8 sessions or 512k with 2–4 sessions.' >&2
        return 1
    fi
}

nano_auto() {
    local available=$1 binary=$2 count=$3
    if [[ -n $count && ! $count =~ ^[2-8]$ ]]; then
        echo 'Set NANO_SESSIONS to a number from 2 to 8.' >&2
        return 1
    fi
    if (( !binary && ${count:-4} <= 4 )) &&
       (( available >= $(nano_required 512k "${count:-4}") )); then
        echo "512k ${count:-4}"
        return
    fi
    local n
    for ((n=${count:-8}; n>=${count:-2}; n--)); do
        if (( available >= $(nano_required 270k "$n") )); then
            echo "270k $n"
            return
        fi
    done
    echo "Insufficient available memory ($available GiB) for a new server. Check running workloads." >&2
    return 1
}

nano_capacity() {
    local available required
    required=$(nano_required "$1" "$2") || return 1
    required=${3:-$required}
    available=$(nano_memory) || return 1
    echo "Profile: $1 x $2; memory: $available GiB available, ~$required GiB for full occupancy."
    if (( available < required )); then
        echo 'Insufficient available memory for another full server. Check running workloads.' >&2
        return 1
    fi
}

nano_libraries() {
    local libs
    if ! libs=$(LC_ALL=C ldd "$1" 2>&1) || [[ $libs == *"not found"* ]]; then
        echo "Cannot load engine. Check glibc, CUDA 13 runtime and cuBLAS: $libs" >&2
        return 1
    fi
}
