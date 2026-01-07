# ⚡ NeuroVoxel Quick Start Guide

Get NeuroVoxel running in 5 minutes on AutoDL servers.

---

## 📋 Prerequisites

- AutoDL server with NVIDIA GPU (RTX 4090 / A100)
- Conda/Miniconda installed
- Project cloned to `/root/autodl-tmp/NeuroVoxel`

---

## 🚀 Installation (3 Steps)

### Step 1: Run Initialization Script

```bash
cd /root/autodl-tmp/NeuroVoxel
bash init_project.sh
```

This will:
- ✅ Create cache directories on data disk
- ✅ Set environment variables
- ✅ Create Conda environment
- ✅ Install all dependencies

**Expected time:** 10-15 minutes

### Step 2: Activate Environment

```bash
conda activate /root/autodl-tmp/conda_envs/neurovoxel
```

### Step 3: Verify Setup

```bash
python verify_setup.py
```

If all checks pass ✅, you're ready to go!

---

## 🎯 Usage

### Option A: Gradio Web Interface (Recommended)

```bash
python app.py
```

Then:
1. Open the URL shown in terminal (e.g., `https://xxxxx.gradio.live`)
2. Upload a medical image
3. Enter anatomical target (e.g., "liver")
4. Click "Run Analysis"

### Option B: Python API

```python
from PIL import Image
from src import NeuroVoxelAgent

# Initialize
agent = NeuroVoxelAgent()

# Load image
image = Image.open("your_medical_image.jpg")

# Run inference
result, metadata = agent.inference(image, text_prompt="liver")

# Show result
result.show()
print(metadata)
```

### Option C: Run Benchmark

```bash
python -m src.benchmark
```

This generates `gpu_performance.md` with performance metrics.

---

## 🐳 Docker Quick Start

```bash
# Build
docker build -t neurovoxel:latest -f docker/Dockerfile .

# Run
docker run --gpus all -p 7860:7860 neurovoxel:latest

# Or use Docker Compose
docker-compose up
```

---

## 🛠️ Troubleshooting

### Issue: "CUDA out of memory"

**Solution:** Reduce image size or use smaller model:
```python
agent = NeuroVoxelAgent()
# Images auto-resize to 1024px max
```

### Issue: "No module named 'sam2'"

**Solution:** Reinstall SAM 2:
```bash
pip install git+https://github.com/facebookresearch/sam2.git
```

### Issue: "Disk quota exceeded"

**Solution:** Environment variables not set correctly:
```bash
# Check
echo $HF_HOME
# Should output: /root/autodl-tmp/cache/huggingface

# Re-run init
bash init_project.sh
```

### Issue: "Florence-2 model download fails"

**Solution:** Check internet connection and HF_HOME:
```bash
export HF_HOME=/root/autodl-tmp/cache/huggingface
python -c "from transformers import AutoModel; AutoModel.from_pretrained('microsoft/Florence-2-base', cache_dir='/root/autodl-tmp/cache/huggingface')"
```

---

## 📊 Performance Expectations

### NVIDIA RTX 4090

| Metric | Value |
|--------|-------|
| Latency (P50) | ~400ms |
| Throughput | 2-3 FPS |
| VRAM | 6-8 GB |

### NVIDIA A100

| Metric | Value |
|--------|-------|
| Latency (P50) | ~300ms |
| Throughput | 3-5 FPS |
| VRAM | 6-8 GB |

---

## 🎓 Example Workflows

### Workflow 1: Single Image Analysis

1. Launch Gradio: `python app.py`
2. Upload CT scan
3. Enter "liver"
4. Get segmented result in < 500ms

### Workflow 2: Batch Processing

```python
from pathlib import Path
from PIL import Image
from src import NeuroVoxelAgent

agent = NeuroVoxelAgent()

for img_path in Path("images/").glob("*.jpg"):
    image = Image.open(img_path)
    result, meta = agent.inference(image, "liver")
    result.save(f"results/{img_path.stem}_result.jpg")
    print(f"Processed {img_path.name}: {meta['detections']} detections")
```

### Workflow 3: Performance Testing

```bash
# Run benchmark
python -m src.benchmark

# View results
cat gpu_performance.md
```

---

## 🔗 Next Steps

- 📖 Read full [README.md](README.md)
- 🏆 Check [Competition Requirements](README.md#competition-compliance)
- 🤝 [Contribute](CONTRIBUTING.md)
- 📈 Review [gpu_performance.md](gpu_performance.md)

---

## 💡 Tips

1. **First Run**: Model downloads may take 5-10 minutes
2. **GPU Warmup**: First inference is slower (warmup), subsequent runs are faster
3. **Image Size**: Resize large images (> 2000px) to 1024px for faster processing
4. **Public URL**: Use Gradio's `share=True` for public demos

---

## ✅ Checklist

Before starting development:

- [ ] Ran `bash init_project.sh`
- [ ] Activated conda environment
- [ ] Ran `python verify_setup.py` (all checks pass)
- [ ] Tested Gradio interface
- [ ] Ran benchmark (optional)

---

**Ready to build amazing medical AI applications!** 🚀

For detailed documentation, see [README.md](README.md).
