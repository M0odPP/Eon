#!/usr/bin/env bash
# Builds and runs the examples with a given compiler, without a C toolchain on PATH.
# The interpreter, the native build and the sanitizer build must print the same output.
#
# Usage: tests/check_examples.sh COMPILER [BUILD_FLAG...]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 COMPILER [BUILD_FLAG...]" >&2
    exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
eonc="$(realpath "$1")"
shift

tools="$(mktemp -d)"
work="$(mktemp -d)"
trap 'PATH=/usr/bin:/bin; rm -rf "$tools" "$work"' EXIT
ln -s "$(command -v sed)" "$tools/sed"

cd "$root"
export PATH="$tools"
for tool in gcc clang cc ld as; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo "error: $tool is still on PATH" >&2
        exit 1
    fi
done

without_times() {
    sed -E 's/ elapsed_ns=[0-9]+//g'
}

for example in examples/*/; do
    example="${example%/}"
    name="${example##*/}"
    interpreted="$("$eonc" run --interp "$example" | without_times)"
    "$eonc" build "$@" -o "$work/$name" "$example"
    native="$("$work/$name" | without_times)"
    "$eonc" build --sanitize -o "$work/${name}_sanitize" "$example"
    sanitized="$("$work/${name}_sanitize" | without_times)"
    if [ "$interpreted" != "$native" ] || [ "$native" != "$sanitized" ]; then
        echo "error: $example prints different output in different modes" >&2
        exit 1
    fi
    echo "ok: $example"
done
