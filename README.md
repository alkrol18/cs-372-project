# Zero-Shot Stem Separation via Query-Conditioned Latent Diffusion

Separate any instrument from a music mix using a plain-text query — no retraining, no stems required at inference time.

---

## What it Does

Given a mixed audio recording (a full song, a rough mix, any multi-instrument audio) and a plain-text description of the instrument you want to isolate (e.g. "isolate the drums"), this system returns a new audio file containing only that instrument. Under the hood, a diffusion model learns to denoise a latent representation of the target stem, guided by a text embedding of the query. "Zero-shot" means you can ask for any instrument without retraining: the model has never seen a rigid list of valid stems, so it generalizes to arbitrary text queries at inference time. The interesting challenge is bridging two very different modalities — language and audio — so that the model understands what "bass guitar" or "lead vocal" means in terms of waveform structure.

---

## Demo

- **Demo video (<=3 min, non-technical):** <!-- VIDEO_LINK_DEMO -->
- **Technical walkthrough (<=10 min, code + ML techniques):** <!-- VIDEO_LINK_TECHNICAL -->

The non-technical demo shows the system separating vocals, drums, and bass from a real song clip, contrasts the query-conditioned output with the original mix, and explains the use case without ML terminology. The technical walkthrough walks through the architecture diagram, training loop, the two bugs that were fixed mid-project, evaluation results, and live inference on a new audio file.

---

## Quick Start

1. **Clone the repo.**
   ```bash
   git clone https://github.com/alkrol18/cs-372-project.git
   cd cs-372-project
   ```

2. **Create environment.**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download pretrained weights.**
   - Stable Audio Open VAE: pulled automatically via `stabilityai/stable-audio-open-1.0` on Hugging Face when `frozen/vae_wrapper.py` initializes.
   - CLAP checkpoint (`music_audioset_epoch_15_esc_90.14.pt`): download from the [LAION-AI/CLAP releases](https://github.com/LAION-AI/CLAP/releases) and place at `checkpoints/clap/music_audioset_epoch_15_esc_90.14.pt`.

4. **Download a model checkpoint.**
   Checkpoints are stored on the DCC cluster at `/usr/project/xtmp/ak724/stem_sep_checkpoints/`. Request access or see the GitHub Releases page <!-- TODO: add release URL --> for a hosted checkpoint.

5. **Run inference.**
   ```bash
   python -m inference.separate \
     --audio path/to/mix.wav \
     --query "isolate the drums" \
     --checkpoint path/to/checkpoint.pt \
     --config configs/dcc.yaml
   ```

   Output is written to `output/separated_stem.wav`. See `SETUP.md` <!-- TODO: write SETUP.md --> for detailed dependency notes and cluster setup.

---

## Architecture

The pipeline is entirely 1-D in the time domain and operates in latent space rather than on raw waveforms.

```
Text query
  └─► CLAP (frozen)
        └─► 512-d text embedding
                              ─┐
Mixture audio (44.1 kHz)       ├─► UNet1D (custom, trained)
  └─► Stable Audio Open        │     + DDIM sampler (50 steps)
      VAE encoder (frozen)     │       └─► predicted stem latent
        └─► 64-ch latent ──────┘               │
                                      VAE decoder (frozen)
                                               │
                                     stem audio (44.1 kHz)
                                               │
                                     Hann-windowed OLA
                                     + residual constraint
                                               │
                                         output WAV
```

**Key design points:**

- **Frozen pretrained models (transfer learning).** The Stable Audio Open VAE (`stabilityai/stable-audio-open-1.0`) and CLAP encoder are loaded with frozen weights. The VAE compresses a 221,184-sample chunk (~5 s at 44.1 kHz) into a `(64, 108)` latent; the CLAP encoder maps a text string to a 512-dimensional embedding. Neither is updated during training.
- **Custom UNet1D trained from scratch.** `models/unet.py` implements a U-Net with time-axis-only pooling/upsampling, FiLM conditioning on the CLAP embedding at each encoder level, and a cross-attention bottleneck. All parameters are randomly initialized and trained on MoisesDB.
- **Cross-modal generation.** The conditioning signal is text; the output is audio. The CLAP embedding bridges the modality gap by projecting the text query into the same embedding space used by the frozen audio encoder.
- **Multi-stage pipeline.** Four distinct stages: VAE encoder → UNet diffusion (DDIM) → VAE decoder → OLA reconstruction.

---

## ML Techniques Used

| Technique | Where in code | Rubric reference |
|---|---|---|
| Modular code design | Top-level packages: `data/`, `models/`, `frozen/`, `diffusion/` (legacy), `training/`, `inference/` | Cat 1 #1 |
| Train / val / test split (90 / 10 / held-out MUSDB18-HQ) | `training/train.py:178-200`, `val_frac: 0.1` in `configs/dcc.yaml:48` | Cat 1 data split |
| Training curves via TensorBoard | `training/train.py` (`SummaryWriter`); logs at `$log_dir/runs/` | Cat 1 training curves |
| PyTorch `DataLoader` with batching + shuffling | `training/train.py` (`DataLoader`, `shuffle=True`, `batch_size=16`) | Cat 1 batching |
| Custom UNet1D architecture | `models/unet.py`, `models/conv_blocks.py`, `models/attention.py` | Cat 1 #9 |
| Mixed precision (bf16) | `training/train.py:158` (`torch.autocast(..., dtype=torch.bfloat16)`) | Cat 1 training |
| GPU / CUDA training (A5000, DCC cluster) | `training/train.py:171`, `run_stem_sep.sh` (`#SBATCH --constraint a5000|a6000|rtx_5000`) | Cat 1 GPU |
| GroupNorm in UNet (normalization) | `models/conv_blocks.py` (`ConvBlock` → `GroupNorm`) | Cat 1 normalization |
| LR scheduling (linear warmup + cosine decay) | `training/train.py:84-91` (`LambdaLR`) | Cat 1 LR scheduling |
| Early stopping (patience=25) | `training/train.py` (best-val-loss tracking) <!-- TODO: confirm patience line --> | Cat 1 regularization |
| Dropout in UNet | `models/conv_blocks.py` (`ConvBlock`) <!-- TODO: confirm dropout present --> | Cat 1 regularization |
| EMA on model weights | `training/train.py:31-79` (`EMA` class, decay=0.999) | Cat 1 regularization |
| Frozen CLAP as text feature extractor | `frozen/clap_wrapper.py`; weights not updated in `training/train.py` | Cat 1 #10 |
| Frozen Stable Audio Open VAE as audio feature extractor | `frozen/vae_wrapper.py`; weights not updated in `training/train.py` | Cat 1 #10 |
| DDIM sampler (custom implementation) | `models/diffusion.py` (`DDIMSampler`, 50 inference steps) | Cat 1 #12 |
| Hann-windowed overlap-add (OLA) reconstruction | `data/preprocessing.py` (`chunk_with_hann`, `ola_reconstruct`) | Cat 1 #11 |
| Residual constraint (-20 dB cap) | `inference/postprocess.py` (`residual_constraint`) | Cat 1 #11 |
| Audio preprocessing pipeline | `data/preprocessing.py` (resample → mono-mix → chunk → OLA) | Cat 1 #11 |
| Cross-modal generation (text → audio) | Full pipeline; CLAP embedding injected via FiLM + cross-attention | Cat 1 #13 |

---

## Evaluation

### Quantitative

| Metric | Value | Notes |
|---|---|---|
| Training loss (step 2800) | 0.3741 | Current run, bootstrapped from `ckpt_epoch100.pt` |
| Training loss (step 4400) | 0.2387 | ~36% reduction over 1,700 steps |
| Steps trained (current run) | <!-- TODO: pull from latest checkpoint --> | Ongoing |
| Epochs completed (total) | <!-- TODO: pull from latest checkpoint --> | Includes pre-bootstrap epochs |
| Val loss (step 2800) | <!-- TODO: pull from TensorBoard export --> | |
| Val loss (step 4400) | <!-- TODO: pull from TensorBoard export --> | |
| SDR on MUSDB18-HQ test split | <!-- TODO: run `scripts/eval_sdr.py` --> | `musdb_root` must be set in `dcc.yaml` |
| SI-SDR on MUSDB18-HQ test split | <!-- TODO: run `scripts/eval_sdr.py` --> | |

*SDR / SI-SDR pending MUSDB18-HQ integration. The `eval_musdb` function in `training/train.py:94` is implemented but silently skipped when `musdb_root` is not found on the cluster path.*

### Qualitative

Listening tests on output WAVs in `samples/` <!-- TODO: populate samples/ directory -->:

- **Vocals query:** The model produces a plausible separation that reduces harmonic instrument energy, but background bleed from guitar chords is audible in the output.
- **Drums query:** Transient onsets are preserved; low-frequency bleed from bass is present, especially on kick hits.
- **Bass query:** Fundamental pitch roughly tracks, but the model produces similar output amplitude (~0.3 max, ~0.07 RMS) regardless of whether the query is "drums" or "bass", indicating that query conditioning is currently partial.
- **Current limitation:** No classifier-free guidance is implemented (no conditioning dropout at training time, no guidance scale at inference), which is the most likely cause of the weak query discrimination. Different text queries shift the output distribution only slightly.

### Iterations of Improvement

| Iteration | Change | Measured impact |
|---|---|---|
| 1 — epoch 100 baseline | Initial UNet1D trained for 100 epochs; `chunks_per_song` bug caused only 15 steps/epoch | val_loss ≈ <!-- TODO: pull from ckpt_epoch100 logs --> |
| 2 — dataset `__len__` fix | Changed `__len__` from `len(tracks)` to `len(tracks) * chunks_per_song`; steps/epoch 15 → 759 | Effective training throughput 50× higher; val_loss dropped from <!-- TODO --> to <!-- TODO --> per epoch |
| 3 — `chunk_with_hann` input fix | Removed Hann window applied to *input* chunks; window now applied only at OLA output stage | Eliminated amplitude modulation artifact on chunk boundaries; qualitative improvement in transient clarity |
| 4 — EMA + bf16 + bootstrap from epoch 100 | Added EMA (decay=0.999), bf16 autocast, resumed from `ckpt_epoch100.pt` | Training loss 0.3741 → 0.2387 over 1,700 steps (~36% reduction) |

---

## Repository Structure

```
cs-372-project/
  configs/           YAML configuration files; dcc.yaml is the active cluster config
  data/
    dataset.py       MoisesDataset — triplet construction, query templates
    preprocessing.py chunk_with_hann, ola_reconstruct, resampling utilities
    augmentation.py  Pitch shift, time stretch, volume jitter, synthetic mix
  models/
    unet.py          StemSeparationUNet — custom UNet1D (encoder, bottleneck, decoder)
    conv_blocks.py   ConvBlock (GroupNorm + SiLU), FiLM, TimestepEmbedding
    attention.py     BottleneckAttention (cross-attention for conditioning)
    diffusion.py     NoiseSchedule (linear beta), DDIMSampler
  frozen/
    vae_wrapper.py   Stable Audio Open VAE — frozen encoder/decoder wrapper
    clap_wrapper.py  CLAP text encoder — frozen, returns 512-d embeddings
  training/
    train.py         Main training loop — EMA, bf16, checkpointing, TensorBoard
    checkpoint.py    save_checkpoint / load_checkpoint helpers
    losses.py        diffusion_mse_loss, smoothness_loss, consistency_loss
  inference/
    separate.py      Production inference — chunk audio, run diffusion, OLA reconstruct
    postprocess.py   residual_constraint (-20 dB cap)
  scripts/           Download and preparation utilities (MoisesDB, MUSDB18-HQ, CLAP)
  evaluation/
    metrics.py       SDR / SI-SDR helpers
  run_stem_sep.sh    SLURM submission script for DCC cluster
  requirements.txt   Python dependencies
```

Production inference path: `inference/separate.py`. The `inference/` directory also contains `postprocess.py` for output post-processing.

---

## Dataset

**Training: MoisesDB** — 243 professionally produced songs with per-instrument stems across genres. Each training example is a triplet: (mixture chunk, target stem chunk, text query). The train/val split is 90/10 by track index (`val_frac: 0.1` in `configs/dcc.yaml`). With `chunks_per_song=50`, each epoch samples approximately 12,150 training examples.

**Evaluation: MUSDB18-HQ** — 150 tracks (50 test) with four fixed stems (vocals, drums, bass, other). Used for held-out SDR/SI-SDR evaluation only; not seen during training.

- MoisesDB: [https://moises.ai/research/moisesdb/](https://moises.ai/research/moisesdb/)
- MUSDB18-HQ: [https://sigsep.github.io/datasets/musdb.html](https://sigsep.github.io/datasets/musdb.html)

---

## Training

**Config file:** `configs/dcc.yaml`

**Launch on DCC cluster:**
```bash
sbatch run_stem_sep.sh
```

**Bootstrap from an existing checkpoint:**
```bash
python -m training.train --config configs/dcc.yaml --mode c --init_checkpoint /path/to/ckpt_epoch100.pt
```

**Key hyperparameters:**

| Parameter | Value |
|---|---|
| Sample rate | 44,100 Hz |
| Chunk size | 221,184 samples (~5.02 s) |
| Batch size | 16 |
| chunks_per_song | 50 |
| Steps per epoch | ~759 |
| Epochs (target) | 1,000 |
| Validation interval | 200 steps |
| Learning rate | 2e-4 (cosine decay, 1,000-step warmup) |
| EMA decay | 0.999 |
| Mixed precision | bf16 |
| Early stopping patience | 25 |

**Expected throughput on A5000:** ~850 optimizer steps / hour.

---

## Inference

**One-shot separation:**
```bash
python -m inference.separate \
  --audio mix.wav \
  --query "isolate the drums" \
  --checkpoint /path/to/best_model.pt \
  --config configs/dcc.yaml
```

**Interactive mode (loop prompt):**
```bash
python -m inference.interactive \
  --checkpoint /path/to/best_model.pt \
  --config configs/dcc.yaml
```

**Debug mode (per-chunk statistics):**
```bash
python -m inference.postprocess   # or use inference/postprocess.py directly
```

All modes load the same `StemSeparationUNet` + DDIM sampler + frozen VAE/CLAP stack. The default DDIM inference uses 50 denoising steps.

---

## Design Decisions

- **Latent diffusion (VAE) instead of waveform diffusion.** Operating directly on 44.1 kHz waveforms with a diffusion model requires extremely deep networks and long inference times. The Stable Audio Open VAE compresses 221,184 samples to a `(64, 108)` latent (2048× compression), making the diffusion problem tractable on a single A5000 GPU while preserving perceptual audio quality through the pretrained decoder.

- **CLAP for text conditioning instead of T5 / BERT.** CLAP was explicitly pretrained on audio-text pairs, so its text embedding space is already aligned with audio content. A general-purpose language model (T5, BERT) would require the UNet to learn the audio-text alignment from scratch using only the diffusion objective, which is a much harder optimization problem given the dataset size.

- **DDIM instead of DDPM for inference.** DDPM requires 1,000 sequential denoising steps; DDIM achieves comparable quality in 50 deterministic steps (~20× speedup) by skipping timesteps along the learned probability path. This makes real-time interactive inference feasible.

- **Train UNet from scratch instead of fine-tuning an existing audio diffusion model.** Existing audio diffusion models (AudioLDM, Stable Audio) are unconditional or music-generation models; their UNets are not conditioned on a mixture signal. Adapting them would require architectural surgery (adding the mixture latent as a second conditioning input) that amounts to retraining the conditioning pathway anyway. Starting from scratch on the exact architecture needed is cleaner.

- **Residual constraint of -20 dB.** Without a magnitude cap, the diffusion model occasionally hallucinates stems louder than the original mixture — a physically impossible result. Capping the predicted stem at 20 dB below the mixture peak is a lightweight post-processing constraint that prevents obvious artifacts while preserving the relative level structure of real stems.

---

## How Pretrained Models Work

**Diffusion process.** A diffusion model is trained in two phases. In the forward process, Gaussian noise is added to a clean signal in small steps over `T=1000` timesteps, eventually turning any signal into pure noise. In the reverse process, a neural network (here the custom UNet1D) learns to predict and remove that noise one step at a time. Given a noisy version of the target stem latent and the current timestep `t`, the UNet predicts the noise component `epsilon` that was added. At inference, the model starts from pure Gaussian noise and iteratively denoises to produce a stem latent. The mixture latent and the CLAP text embedding are given to the UNet at every denoising step so it knows *what* to denoise toward.

**Text conditioning via cross-attention.** The 512-dimensional CLAP text embedding is projected to `cond_dim=768` and injected into the UNet in two ways: (1) FiLM (Feature-wise Linear Modulation) layers in the encoder rescale and shift the feature maps channel-wise using the text embedding, providing a coarse global signal; (2) a cross-attention layer in the bottleneck attends over the text embedding, allowing the UNet to selectively weight parts of the query representation at finer granularity. The mixture latent is concatenated to the noisy stem latent along the channel dimension before the first encoder block, giving the UNet full spatial access to the mixture throughout denoising.

**DDIM acceleration.** Standard DDPM sampling is a Markov chain that must be traversed in order — skipping steps breaks the chain. DDIM (Denoising Diffusion Implicit Models) reformulates the reverse process as a non-Markovian deterministic ODE, whose integral can be approximated with far fewer function evaluations. In practice this means the model trained with 1,000 noising steps can be sampled in 50 steps at inference with only a small quality penalty and no retraining.

---

## Limitations and Future Work

Query conditioning is currently weak: drums and guitar queries produce outputs with similar amplitude profiles (~0.3 peak, ~0.07 RMS), suggesting the UNet has learned to separate by general spectral properties rather than by query content. The most likely fix is classifier-free guidance, which requires randomly dropping the text conditioning during training (with probability ~0.1) and then using guidance scale at inference to amplify the conditioned direction — this is not yet implemented. SDR / SI-SDR evaluation on MUSDB18-HQ is scripted (`training/train.py:eval_musdb`) but not yet integrated into the training loop due to a missing `musdb_root` path on the current cluster allocation. A web frontend for interactive separation was planned but not deployed. Future iterations should also explore larger UNet capacity and longer training with curriculum over stem types.

---

## Individual Contributions

This is a solo project; all design, implementation, training, and evaluation by Alex Krol.

---

## Citations

```bibtex
@article{borsos2023audiolm,
  title   = {Zero-Shot Audio Source Separation through Query-Based Learning from Weakly-Labeled Data},
  author  = {Liu, Haohe and Kong, Qiuqiang and Tian, Qiao and Zhao, Yan and Wang, DeLiang and Huang, Chuanzeng and Wang, Yuxuan},
  journal = {arXiv preprint arXiv:2112.09489},
  year    = {2021}
}

@article{evans2024stable,
  title   = {Stable Audio Open},
  author  = {Evans, Zach and Parker, Julian D and Carr, CJ and Zukowski, Zack and Taylor, Josiah and Pons, Jordi},
  journal = {arXiv preprint arXiv:2407.14358},
  year    = {2024},
  url     = {https://arxiv.org/abs/2407.14358}
}

@inproceedings{laionclap2023,
  title     = {Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation},
  author    = {Wu, Yusong and Chen, Ke and Zhang, Tianyu and Hui, Yuchen and Berg-Kirkpatrick, Taylor and Dubnov, Shlomo},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2211.06687}
}

@inproceedings{pereira2023moisesdb,
  title     = {{MoisesDB}: A Dataset for Source Separation Beyond 4-Stems},
  author    = {Pereira, Igor and Pereira, Felipe and Souza, Rodrigo and Kosta, Luís and Araujo, Alessandro and Ramires, Antonio and Dias, Gabriel and Bitteur, Hervé and Rocamora, Martín and Biscainho, Luiz W. P. and others},
  booktitle = {International Society for Music Information Retrieval (ISMIR)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2307.15913}
}

@inproceedings{musdb18hq,
  title     = {{MUSDB18-HQ} — An Uncompressed Version of {MUSDB18}},
  author    = {Rafii, Zafar and Liutkus, Antoine and St{\"o}ter, Fabian-Robert and Mimilakis, Stylianos Ioannis and Bitteur, Rachel},
  year      = {2019},
  url       = {https://doi.org/10.5281/zenodo.3338373}
}
```

---

## Acknowledgments and AI Tool Use

**Compute and data.** Training was performed on the Duke Compute Cluster (DCC) using NVIDIA A5000 GPUs. The MoisesDB and MUSDB18-HQ datasets were used for training and evaluation respectively; all dataset licenses apply.

**AI tools.** This project used Anthropic's Claude (Claude Code / Cowork mode) for scaffolding, debugging session pair-programming, and drafting documentation. Detailed per-file and per-function attribution — specifying what was generated, what was modified, and what was substantially reworked by the author — is provided in `ATTRIBUTION.md` and in inline code comments (`# AI-assisted (<tool>): ...` or `# Generated by <tool>, modified by author`). All model architecture decisions, training configuration choices, evaluation methodology, hyperparameter tuning, and final code review were performed by the author. See `ATTRIBUTION.md` for the substantive account required by Cat 1 #99.
