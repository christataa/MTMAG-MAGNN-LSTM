#!/bin/bash
#
# Run GMAN-style MAGNN Training Pipeline
# Uses distance-based graph construction with Gaussian kernel
# Now uses spectral embeddings (no gensim required)
#

echo "=========================================="
echo "GMAN-MAGNN Training Pipeline"
echo "=========================================="
echo ""

# Activate virtual environment if it exists
if [ -d "venv/bin" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Check dependencies
echo "Checking dependencies..."
python3 -c "import sklearn" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  scikit-learn not found. Installing dependencies..."
    pip install pandas numpy scikit-learn torch matplotlib networkx seaborn
fi

# Run the pipeline
echo ""
echo "Starting GMAN-MAGNN pipeline..."
echo ""

python3 run_gman_magnn.py

echo ""
echo "=========================================="
echo "Pipeline complete!"
echo "Check outputs/gman_magnn/ for results"
echo "=========================================="

