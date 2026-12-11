#!/usr/bin/env bash
# Builds the documentation site (README.md as the home page, the other Markdown pages and the
# Doxygen API reference) with docs/Doxyfile, as the GitHub Pages workflow
# (.github/workflows/docs.yml) publishes it.
#
# Usage: docs/build_site.sh [--out DIR] [--serve [PORT]]
#   --out DIR      output directory (default: local_testing/docs_site, which git ignores);
#                  the site is DIR/html
#   --serve [PORT] serve the site afterwards on http://localhost:PORT (default 8000)
#
# Uses Doxygen $DOXYGEN_VERSION (pinned below): if the doxygen on PATH is another version, on
# Linux x86_64 the official release binary is downloaded once into local_testing/tools/ (which
# git ignores). Doxygen 1.17.0 renders [text](#section) links with their text twice, and
# versions before 1.10 lack the GitHub-style heading anchors the README's links use.
# Graphviz (dot) is needed for the graphs. Run web/build.sh first to include the live demo (demo/).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$root/local_testing/docs_site"
serve=""
port=8000

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) out="$2"; shift 2 ;;
        --serve)
            serve=1; shift
            if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then port="$1"; shift; fi ;;
        -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

DOXYGEN_VERSION="1.16.1"
doxygen="$(command -v doxygen || true)"
if [[ -z "$doxygen" || "$("$doxygen" --version | awk '{print $1}')" != "$DOXYGEN_VERSION" ]]; then
    pinned="$root/local_testing/tools/doxygen-$DOXYGEN_VERSION/bin/doxygen"
    if [[ ! -x "$pinned" && "$(uname -s)-$(uname -m)" == Linux-x86_64 ]]; then
        echo "Downloading doxygen $DOXYGEN_VERSION into local_testing/tools/"
        mkdir -p "$root/local_testing/tools"
        curl -fsSL "https://github.com/doxygen/doxygen/releases/download/Release_${DOXYGEN_VERSION//./_}/doxygen-$DOXYGEN_VERSION.linux.bin.tar.gz" \
            | tar xz -C "$root/local_testing/tools" "doxygen-$DOXYGEN_VERSION/bin/doxygen"
    fi
    if [[ -x "$pinned" ]]; then
        doxygen="$pinned"
    elif [[ -z "$doxygen" ]]; then
        echo "doxygen not found on PATH; install $DOXYGEN_VERSION (https://www.doxygen.nl/download.html)" >&2
        exit 1
    else
        echo "warning: using doxygen $("$doxygen" --version | awk '{print $1}') from PATH, not $DOXYGEN_VERSION: the pages may differ from the published site" >&2
    fi
fi
echo "Using $doxygen ($("$doxygen" --version | awk '{print $1}'))"

mkdir -p "$out"
out="$(cd "$out" && pwd)"
rm -rf "$out/html"

config="$(cat "$root/docs/Doxyfile")"
if ! command -v dot >/dev/null; then
    echo "warning: Graphviz (dot) not found, building without graphs" >&2
    config+=$'\nHAVE_DOT = NO'
fi

cd "$root"
SPACETIME_DOCS_OUT="$out" "$doxygen" - <<< "$config"

# The README's raw <img> tags point at docs/images/, which doxygen does not copy, and LICENSE
# is not a Markdown page, so its link is left as is.
mkdir -p "$out/html/docs"
cp -r "$root/docs/images" "$out/html/docs/"
cp "$root/LICENSE" "$out/html/LICENSE"
touch "$out/html/.nojekyll"
# The live demo (web/build.sh's output), which the home page shows in place of its title figure
# (docs/header.html); without a build of it, the figure stays.
if [[ -f "$root/web/dist/spacetime_demo.wasm" ]]; then
    mkdir -p "$out/html/demo"
    cp "$root"/web/dist/{index.html,worker.js,spacetime_demo.js,spacetime_demo.wasm,spacetime_demo.data} "$out/html/demo/"
else
    echo "note: web/dist/ is not built (web/build.sh), so the site has no live demo" >&2
fi
# Doxygen titles a link to a directory's README with its absolute path: drop the checkout's.
{ grep -rlF "$root/" "$out/html" --include="*.html" || true; } | while read -r f; do
    sed -i.bak "s|$root/||g" "$f" && rm -f "$f.bak"
done

echo "Site built in $out/html"
if [[ -n "$serve" ]]; then
    echo "Serving on http://localhost:$port (Ctrl+C to stop)"
    exec python3 -m http.server --directory "$out/html" "$port"
fi
