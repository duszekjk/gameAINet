#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
command -v python3.11 >/dev/null || { echo "Install Python 3.11 first."; exit 1; }
PYTHON=python3.11 bash training/setup.sh
swift build -c release
bin="$(swift build -c release --show-bin-path)/GameAINet"
app="$HOME/Applications/GameAINet.app"
mkdir -p "$app/Contents/MacOS"
cp "$bin" "$app/Contents/MacOS/GameAINet"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>GameAINet</string>
<key>CFBundleIdentifier</key><string>com.duszekjk.gameainet</string>
<key>CFBundleName</key><string>GameAINet</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>26.0</string>
</dict></plist>
PLIST
codesign --force --sign - "$app"
echo "Installed $app. Keep the source checkout at $root."
open "$app"
