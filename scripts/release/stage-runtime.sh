#!/usr/bin/env bash
# Add the Millie 2 serving files from an extracted Millie Runtime 0.2.0 release.
set -euo pipefail
runtime=${1:?Pass the extracted Millie Runtime directory}
dest=${2:?Pass the CLI bundle directory}
mkdir -p "$dest/bin" "$dest/share" "$dest/licenses"
cp "$runtime/bin/millie-chat" "$runtime/bin/millie-serve" "$dest/bin/"
cp -R "$runtime/share/." "$dest/share/"
cp -R "$runtime/licenses/." "$dest/licenses/"
cp "$runtime/LICENSE" "$dest/licenses/LICENSE.Millie-Runtime"
if [[ -f "$runtime/lib/libmlx.dylib" ]]; then
    mkdir -p "$dest/lib"
    cp -R "$runtime/lib/." "$dest/lib/"
    cp "$(dirname "$0")/millie-managed-mac.py" "$dest/bin/"
else
    cp "$runtime/bin/libvulkan.so.1" "$dest/bin/"
fi
