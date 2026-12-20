#!/usr/bin/env bash
set -euo pipefail

URL="https://www-nds.iaea.org/public/download-endf/CENDL-3.2/n/"

listing=$(curl -fsSL --max-time 60 "$URL") || {
    echo "ERROR: failed to fetch $URL (curl returned non-2xx or transport error)" >&2
    echo "       If HTTP 403, disconnect from VPN — IAEA's Cloudflare gate filters" >&2
    echo "       commercial-VPN exit IPs by reputation." >&2
    exit 1
}
if [ -z "$listing" ]; then
    echo "ERROR: empty listing from $URL" >&2
    exit 1
fi

# Mass zero denotes a natural element.
triples=$(printf '%s' "$listing" \
    | grep -oE 'n_[0-9]+-[A-Za-z]+-[0-9]+_[0-9]+\.zip' \
    | awk -F'[_.-]' '$4 > 0 { printf "%d %d %d\n", $2, $4, $5 }' \
    | sort -k1,1n -k2,2n \
    | uniq)

echo "$triples" | awk -v expect_min=200 -v expect_max=350 '
    {
        z=$1; a=$2; mat=$3
        if (z < 0 || z > 118)             { printf "ERROR: Z=%d out of range\n", z > "/dev/stderr"; exit 1 }
        if (a < z)                         { printf "ERROR: A=%d < Z=%d\n", a, z > "/dev/stderr"; exit 1 }
        if (mat < 1 || mat > 9999)         { printf "ERROR: MAT=%d out of 4-digit range\n", mat > "/dev/stderr"; exit 1 }
        n++
    }
    END {
        if (n < expect_min || n > expect_max) {
            printf "ERROR: %d entries — outside expected [%d, %d] for CENDL-3.2\n", n, expect_min, expect_max > "/dev/stderr"
            exit 1
        }
        printf "validation OK: %d entries\n", n > "/dev/stderr"
    }
'

printf '%s\n' "$triples" | python3 "$(dirname "$0")/neutron_tables.py" CENDL_3_2_MAT_TABLE
