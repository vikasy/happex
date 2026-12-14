#!/bin/bash
set -euo pipefail

source_dir="$(cd "$(dirname "$0")" && pwd)"
bundle="${1:?Usage: bash build.sh /absolute/path/Happex.app}"
if [[ -e "$bundle" ]]; then
    printf 'The output already exists: %s\n' "$bundle" >&2
    exit 1
fi
mkdir -p "$bundle/Contents/MacOS" "$bundle/Contents/Resources"
/usr/bin/install -m 644 "$source_dir/Info.plist" "$bundle/Contents/Info.plist"
cache_dir="$(mktemp -d /tmp/happex-swift.XXXXXX)"
iconset="$cache_dir/Happex.iconset"
mkdir "$iconset"
/usr/bin/qlmanage -t -s 1024 -o "$cache_dir" "$source_dir/../assets/happex-logo.svg" >/dev/null
for size in 16 32 128 256 512; do
    /usr/bin/sips -z "$size" "$size" "$cache_dir/happex-logo.svg.png" \
        --out "$iconset/icon_${size}x${size}.png" >/dev/null
    /usr/bin/sips -z "$((size * 2))" "$((size * 2))" "$cache_dir/happex-logo.svg.png" \
        --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
/usr/bin/iconutil -c icns "$iconset" -o "$bundle/Contents/Resources/Happex.icns"
/usr/bin/swiftc -module-cache-path "$cache_dir" -O "$source_dir/Happex.swift" -o "$bundle/Contents/MacOS/Happex"
/usr/bin/codesign --force --sign - "$bundle"
