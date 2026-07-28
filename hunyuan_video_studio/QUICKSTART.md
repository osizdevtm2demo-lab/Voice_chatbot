# Hunyuan Video Studio - Quick Start Guide

## Installation & Setup

### 1. Install Dependencies

```bash
cd hunyuan_video_studio
pip install -r requirements.txt
```

**Note:** The model requires approximately 30GB of storage and significant GPU VRAM (16GB+ recommended).

### 2. Set Hugging Face Token (Optional)

Some models require authentication:

```bash
export HF_TOKEN="your_huggingface_token"
```

### 3. Launch Application

```bash
python app.py
```

The GUI will open at `http://localhost:7860`

---

## Usage Workflow

### First Time Setup

1. **Download Model**
   - Click "📥 Download Model" in the GUI
   - Wait for download (~30GB, may take 10-30 minutes depending on connection)
   - Download supports resume if interrupted

2. **Load Pipeline**
   - Click "🚀 Load Pipeline"
   - Wait for initialization (1-2 minutes)
   - Status will show "✅ Pipeline Ready"

### Generate Video

1. **Enter Prompt**
   ```
   Example: A majestic dragon flying above snowy mountains during sunset with cinematic lighting
   ```

2. **Click "✨ Auto-Enhance Prompt"** (optional)
   - Automatically improves prompt quality
   - Adds appropriate negative prompts

3. **Adjust Settings**
   - **Resolution**: 512×512, 720p, 768×768, or 1024×576
   - **Duration**: 2-20 seconds
   - **FPS**: 8-30 frames per second
   - **Advanced** (in accordion):
     - Inference Steps: 10-100 (higher = better quality)
     - CFG Scale: 1-15 (controls prompt adherence)
     - Seed: For reproducible results

4. **Generate**
   - Click "🎬 Generate Video"
   - Monitor progress bar
   - Typical generation: 3-10 minutes

5. **View & Save**
   - Preview in embedded player
   - Videos saved to `outputs/videos/`
   - Click "📁 Open Outputs Folder" to browse

---

## Settings Reference

### Quality vs Speed

| Setting | Fast Draft | Balanced | High Quality |
|---------|-----------|----------|--------------|
| Steps | 20-25 | 40-50 | 70-100 |
| CFG Scale | 6.5-7.0 | 7.5 | 8.0-9.0 |
| Time (est.) | ~2 min | ~5 min | ~10 min |

### Resolution & VRAM

| Resolution | Min VRAM | Recommended |
|------------|----------|-------------|
| 512×512 | 8 GB | 10 GB |
| 720p | 12 GB | 16 GB |
| 1024×576 | 14 GB | 20 GB |

### Duration Tips

- Short videos (2-5s): Good for testing prompts
- Medium (5-10s): Standard for most use cases
- Long (10-20s): Requires more VRAM and time

---

## Troubleshooting

### Out of Memory (OOM)

**Symptoms:** Generation fails with CUDA out of memory error

**Solutions:**
1. Reduce resolution
2. Shorten duration
3. Enable CPU offload in `config.py`:
   ```python
   ENABLE_CPU_OFFLOAD = True
   ```
4. Close other GPU applications

### Slow Download

**Solutions:**
1. Download supports automatic resume
2. Check internet connection
3. Try different network/time

### Poor Quality Results

**Tips:**
1. Use more descriptive prompts
2. Increase inference steps
3. Adjust CFG scale (7-9 is usually good)
4. Use auto-enhance feature
5. Add style keywords: "cinematic", "photorealistic", "8K"

### Model Won't Load

**Check:**
1. Download completed successfully
2. Sufficient disk space (50GB+)
3. Hugging Face token set (if required)
4. Check logs: `logs/application.log`

---

## File Locations

```
hunyuan_video_studio/
├── models/              # Downloaded models
├── outputs/
│   └── videos/          # Generated videos
├── logs/
│   └── application.log  # Detailed logs
└── cache/               # Temporary files
```

---

## Advanced Configuration

Edit `config.py` to customize:

### Change Default Settings
```python
DEFAULT_RESOLUTION = "720p"
DEFAULT_DURATION = 5
DEFAULT_STEPS = 50
```

### Memory Optimization
```python
ENABLE_VAE_TILING = True      # Reduces VRAM usage
ENABLE_ATTENTION_SLICING = True  # Better for large resolutions
ENABLE_CPU_OFFLOAD = False    # Set True for low VRAM
```

### Model Settings
```python
DTYPE = "float16"  # Use "bfloat16" for Ampere+ GPUs (RTX 30xx+)
```

---

## Performance Tips

1. **Use GPU**: Ensure CUDA is available (`nvidia-smi`)
2. **Close Background Apps**: Free up VRAM
3. **Batch Similar Prompts**: Keep model loaded for multiple generations
4. **Start Low**: Test with lower resolution/steps first
5. **Monitor VRAM**: Watch GPU status in the interface

---

## Support

- **Logs**: Check `logs/application.log` for detailed errors
- **GitHub**: Report issues on the repository
- **Documentation**: See full README.md for comprehensive guide

---

**Happy Creating! 🎬✨**
