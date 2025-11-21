#!/bin/bash
# Run MTMAG-MAGNN Pipeline
# This script trains the MAGNN model with MTMAG graph construction
# and outputs metrics, visualizations, and spatial embeddings

echo "=========================================="
echo "MTMAG-MAGNN Pipeline Runner"
echo "=========================================="
echo ""

cd "$(dirname "$0")"

# Activate virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    pip install --upgrade pip
    pip install numpy pandas torch scikit-learn matplotlib seaborn
else
    source venv/bin/activate
fi

# Run the pipeline
echo "Starting MTMAG-MAGNN pipeline..."
echo "This will:"
echo "  1. Build MTMAG graph from training data"
echo "  2. Train MAGNN model with graph attention"
echo "  3. Extract spatial embeddings"
echo "  4. Evaluate on test set (MSE, RMSE, MAE, R², MAPE)"
echo "  5. Generate visualizations"
echo ""
echo "Output directory: outputs/mtmag_magnn/"
echo ""

python3 run_mtmag_magnn.py 2>&1 | tee outputs/mtmag_magnn_run.log

echo ""
echo "=========================================="
echo "Pipeline complete!"
echo "Check outputs/mtmag_magnn/ for results"
echo "=========================================="

