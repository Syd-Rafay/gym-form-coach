#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
destination="$repo_root/ios/CurlCoach/CurlCoach/Resources/pose_landmarker_heavy.task"
url="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
expected="64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"

verify_model() {
    actual=$(shasum -a 256 "$1" | awk '{print $1}')
    if [ "$actual" != "$expected" ]; then
        printf 'Pose model SHA-256 mismatch: expected %s, got %s\n' "$expected" "$actual" >&2
        return 1
    fi
}

if [ -f "$destination" ]; then
    verify_model "$destination"
    printf 'Verified existing pose model: %s\n' "$destination"
    exit 0
fi

temporary=$(mktemp "${TMPDIR:-/tmp}/pose_landmarker_heavy.XXXXXX")
trap 'rm -f "$temporary"' EXIT HUP INT TERM
curl --fail --location --silent --show-error "$url" --output "$temporary"
verify_model "$temporary"
mkdir -p "$(dirname "$destination")"
mv "$temporary" "$destination"
trap - EXIT HUP INT TERM
printf 'Downloaded and verified pose model: %s\n' "$destination"
