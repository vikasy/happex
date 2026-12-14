#!/bin/bash
set -euo pipefail

source_dir="$(cd "$(dirname "$0")" && pwd)"
bundle="${1:?Usage: bash build.sh /absolute/path/Happex.app}"
if [[ -e "$bundle" ]]; then
    printf 'The output already exists: %s\n' "$bundle" >&2
    exit 1
fi
mkdir -p "$bundle/Contents/MacOS"
/usr/bin/install -m 644 "$source_dir/Info.plist" "$bundle/Contents/Info.plist"
cache_dir="$(mktemp -d /tmp/happex-swift.XXXXXX)"
/usr/bin/swiftc -module-cache-path "$cache_dir" -O "$source_dir/Happex.swift" -o "$bundle/Contents/MacOS/Happex"
/usr/bin/codesign --force --sign - "$bundle"
