#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER_DIR="$ROOT/paper"

echo "[1/2] Regenerating figures from archived results..."
if command -v uv >/dev/null 2>&1; then
  uv run --offline --no-project --with matplotlib --with numpy python "$PAPER_DIR/generate_figures.py" \
    || uv run --no-project --with matplotlib --with numpy python "$PAPER_DIR/generate_figures.py"
else
  python3 "$PAPER_DIR/generate_figures.py"
fi

echo "[2/2] Compiling paper1.pdf..."
cd "$PAPER_DIR"
if command -v tectonic >/dev/null 2>&1; then
  tectonic --keep-logs main.tex >/dev/null
elif [ -x "$HOME/.local/bin/tectonic" ]; then
  "$HOME/.local/bin/tectonic" --keep-logs main.tex >/dev/null
elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  bibtex main >/dev/null
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  pdflatex -interaction=nonstopmode main.tex >/dev/null
else
  echo "Error: install tectonic or pdflatex+bibtex to build paper1.pdf." >&2
  exit 1
fi

cp -f main.pdf paper1.pdf
if grep -nE "^!|LaTeX Error|Undefined|Reference .* undefined|Citation .* undefined|Overfull|Underfull" main.log; then
  echo "Warning: check main.log above." >&2
  exit 1
fi
rm -f main.pdf main.log main.blg main.aux main.bbl main.out main.toc
echo "Done: $PAPER_DIR/paper1.pdf"
