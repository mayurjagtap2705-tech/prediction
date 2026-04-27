#!/bin/bash
# ─────────────────────────────────────────────
#  Startup Investment Safety Predictor
#  Usage:
#    ./run.sh                          → interactive mode
#    ./run.sh 150000 130000 300000 California  → quick predict
# ─────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Check Python
if ! command -v python3 &>/dev/null; then
    echo "❌ python3 not found. Please install Python 3."
    exit 1
fi

# Install dependencies if missing
python3 -c "import sklearn, pandas, numpy" 2>/dev/null || {
    echo "📦 Installing dependencies..."
    pip install pandas numpy scikit-learn -q
}

# Run
python3 "$SCRIPT_DIR/main.py" "$@"
