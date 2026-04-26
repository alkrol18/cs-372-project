# Setup Guide — Zero-Shot Stem Separation

---

## Prerequisites

| Requirement | Version / Notes |
|---|---|
| Python | 3.10 (other versions untested) |
| CUDA | 11.8 or higher |
| GPU VRAM | ≥ 24 GB (tested on NVIDIA A5000, A6000, RTX 5000) |
| Disk space | ~250 GB for datasets (MoisesDB ~120 GB, MUSDB18-HQ ~30 GB, working space) |

---

## Environment Setup

```bash
conda create -n stem_sep python=3.10
conda activate stem_sep
pip install -r requirements.txt
```

**Pinned versions that matter:**

| Package | Minimum version | Why it matters |
|---|---|---|
| `torch` | 2.1.0 | `torch.autocast` with `dtype=torch.bfloat16` requires 2.x |
| `torchaudio` | 2.1.0 | Must match `torch` major version |
| `transformers` | 4.36.0 | Stable Audio Open VAE uses `AutoModel` loading from this release |
| `diffusers` | 0.25.0 | Required by `stable-audio-tools` |
| `stable-audio-tools` | 1.0.0 | Wraps the Stable Audio Open VAE |
| `laion-clap` | 1.1.4 | CLAP checkpoint format changed between versions |

---

## Pretrained Weight Downloads

### Stable Audio Open VAE

The VAE auto-downloads from HuggingFace when `frozen/vae_wrapper.py` initializes. You must:

1. Accept the model license at https://huggingface.co/stabilityai/stable-audio-open-1.0
2. Log in to HuggingFace:
   ```bash
   huggingface-cli login
   ```
   or set `HF_TOKEN` in your environment:
   ```bash
   export HF_TOKEN=hf_...
   ```

The weights are cached to `~/.cache/huggingface/` on first run. No manual file placement is needed.

### LAION-CLAP Checkpoint

Download `music_audioset_epoch_15_esc_90.14.pt` from the [LAION-AI/CLAP releases page](https://github.com/LAION-AI/CLAP/releases) and place it at:

```
checkpoints/clap/music_audioset_epoch_15_esc_90.14.pt
```

Create the directory if it doesn't exist:
```bash
mkdir -p checkpoints/clap
```

---

## Dataset Preparation

### MoisesDB (training)

```bash
bash scripts/download_moisesdb.sh
python scripts/prepare_moisesdb.py
```

Set the path in `configs/dcc.yaml`:
```yaml
paths:
  moisesdb_root: /path/to/moisesdb
```

### MUSDB18-HQ (evaluation)

```bash
bash scripts/download_musdb18.sh
python scripts/prepare_musdb.py
```

Set the path in `configs/dcc.yaml`:
```yaml
paths:
  musdb_root: /path/to/musdb18hq
```

---

## Cluster Setup (DCC-Specific)

The SLURM submission script is `run_stem_sep.sh`. Key directives:

```bash
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a5000|a6000|rtx_5000"   # request 24+ GB VRAM nodes
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
```

Logs are written to `/usr/project/xtmp/ak724/stem_sep_logs/`. Submit with:

```bash
sbatch run_stem_sep.sh
```

**Expected wall time:** ~850 optimizer steps/hour on A5000; a full 24-hour job completes ~20,000 steps.

**Bootstrap from a checkpoint:**
```bash
python -m training.train --config configs/dcc.yaml --mode c \
  --init_checkpoint /usr/project/xtmp/ak724/stem_sep_checkpoints/ckpt_epoch100.pt
```

---

## Sanity Check

Before launching a full training run, verify that the VAE, CLAP, and UNet forward pass all work:

```bash
python scripts/sanity_check.py --config configs/dcc.yaml
```

Expected output (abbreviated):
```
[sanity] VAE encode: input (1, 1, 221184) → latent (1, 64, 108)  ✓
[sanity] VAE decode: latent (1, 64, 108) → output (1, 1, 221184)  ✓
[sanity] CLAP text embedding: shape (1, 512)  ✓
[sanity] UNet forward: output shape (1, 64, 108)  ✓
[sanity] All checks passed.
```

---

## Common Issues

| Issue | Cause | Fix |
|---|---|---|
| `WARNING: flash_attn not found, using default attention` | `flash_attn` is optional and not in `requirements.txt` | Safe to ignore; does not affect correctness |
| `bash: cannot create file: noclobber is set` | DCC default shell sets `noclobber`, blocking `>` redirects | Use `>|` instead of `>` when writing scripts, or run `set +C` before the command |
| `Unexpected key(s) in state_dict: ...` on CLAP load | CLAP checkpoint has extra keys not used by the wrapper | Expected; the warnings are printed and ignored. The embedding output is correct |
| `musdb_root not found: ... — skipping SDR eval` | `paths.musdb_root` in `dcc.yaml` points to a path that doesn't exist yet | Set `musdb_root` to the actual MUSDB18-HQ directory after downloading |
| OOM on A5000 during training | Batch size too large for available VRAM | Reduce `batch_size` in `configs/dcc.yaml` (default 16; try 8) |
