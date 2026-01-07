#!/bin/bash
set -e

# NeuroVoxel Initialization Script
# Critical: Prevents AutoDL system disk overflow by redirecting all cache to data disk

echo "=================================================="
echo "   NeuroVoxel Environment Setup (AutoDL Safe)    "
echo "=================================================="
echo ""

# 1. Define Data Disk Paths
PROJECT_ROOT="/root/autodl-tmp/NeuroVoxel"
CACHE_DIR="/root/autodl-tmp/cache"
CONDA_ENV_PATH="/root/autodl-tmp/conda_envs/neurovoxel"

echo "✅ Step 1: Creating Cache Directories on Data Disk..."
mkdir -p "$CACHE_DIR/huggingface"
mkdir -p "$CACHE_DIR/torch"
mkdir -p "$CACHE_DIR/pip"
mkdir -p "/root/autodl-tmp/conda_envs"
echo "   Cache directories created at: $CACHE_DIR"
echo ""

# 2. Export Environment Variables (Critical)
echo "✅ Step 2: Setting Environment Variables..."
export HF_HOME="$CACHE_DIR/huggingface"
export TRANSFORMERS_CACHE="$CACHE_DIR/huggingface"
export HF_DATASETS_CACHE="$CACHE_DIR/huggingface/datasets"
export TORCH_HOME="$CACHE_DIR/torch"
export PIP_CACHE_DIR="$CACHE_DIR/pip"

# Persist to shell profile
ENV_FILE="$HOME/.bashrc"
if ! grep -q "# NeuroVoxel Environment" "$ENV_FILE"; then
    echo "" >> "$ENV_FILE"
    echo "# NeuroVoxel Environment Variables (AutoDL Safe)" >> "$ENV_FILE"
    echo "export HF_HOME=$CACHE_DIR/huggingface" >> "$ENV_FILE"
    echo "export TRANSFORMERS_CACHE=$CACHE_DIR/huggingface" >> "$ENV_FILE"
    echo "export HF_DATASETS_CACHE=$CACHE_DIR/huggingface/datasets" >> "$ENV_FILE"
    echo "export TORCH_HOME=$CACHE_DIR/torch" >> "$ENV_FILE"
    echo "export PIP_CACHE_DIR=$CACHE_DIR/pip" >> "$ENV_FILE"
    echo "   Environment variables added to $ENV_FILE"
fi
echo "   Environment variables configured!"
echo ""

# 3. Check Conda Installation
echo "✅ Step 3: Checking Conda Installation..."
if ! command -v conda &> /dev/null; then
    echo "❌ ERROR: Conda not found! Please install Miniconda/Anaconda first."
    exit 1
fi
echo "   Conda found: $(conda --version)"
echo ""

# 4. Create Conda Environment (Using PREFIX to avoid system disk)
echo "✅ Step 4: Creating Conda Environment..."
if [ -d "$CONDA_ENV_PATH" ]; then
    echo "   Environment already exists at: $CONDA_ENV_PATH"
    read -p "   Do you want to recreate it? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "   Removing existing environment..."
        rm -rf "$CONDA_ENV_PATH"
    else
        echo "   Skipping environment creation."
        echo ""
        echo "=================================================="
        echo "   🎉 Environment Ready!"
        echo "=================================================="
        echo "   Activate with:"
        echo "   conda activate $CONDA_ENV_PATH"
        echo "=================================================="
        exit 0
    fi
fi

echo "   Creating environment with Python 3.10..."
conda create -p "$CONDA_ENV_PATH" python=3.10 -y

# 5. Activate Environment
echo ""
echo "✅ Step 5: Activating Environment..."
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV_PATH"

# 6. Upgrade pip
echo ""
echo "✅ Step 6: Upgrading pip..."
pip install --upgrade pip setuptools wheel

# 7. Install PyTorch with CUDA (NVIDIA GPU optimized)
echo ""
echo "✅ Step 7: Installing PyTorch with CUDA 12.1..."
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 8. Install Project Dependencies
echo ""
echo "✅ Step 8: Installing Project Dependencies..."
cd "$PROJECT_ROOT"
pip install -r requirements.txt

# 9. Verify GPU Access
echo ""
echo "✅ Step 9: Verifying GPU Access..."
python -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU Count: {torch.cuda.device_count()}'); print(f'GPU Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# 10. Success Message
echo ""
echo "=================================================="
echo "   🎉🎉🎉 ENVIRONMENT READY! 🎉🎉🎉"
echo "=================================================="
echo ""
echo "   📁 Project Root: $PROJECT_ROOT"
echo "   🧠 Conda Environment: $CONDA_ENV_PATH"
echo "   💾 Cache Directory: $CACHE_DIR"
echo ""
echo "   🚀 To activate the environment, run:"
echo ""
echo "      conda activate $CONDA_ENV_PATH"
echo ""
echo "   📝 Then start the Gradio app with:"
echo ""
echo "      python app.py"
echo ""
echo "=================================================="
