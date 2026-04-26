# Zero-Shot Stem Separation via Query-Conditioned Latent Diffusion

Separate any instrument from a music mix using a plain-text query — no retraining, no stems required at inference time.

---

## What it Does

Given a mixed audio recording (a full song, a rough mix, any multi-instrument audio) and a plain-text description of the instrument you want to isolate (e.g. "isolate the drums"), this system returns a new audio file containing only that instrument. Under the hood, a diffusion model learns to denoise a latent representation of the target stem, guided by a text embedding of the query. "Zero-shot" means you can ask for any instrument without retraining: the model has never seen a rigid list of valid stems, so it generalizes to arbitrary text queries at inference time. The interesting challenge is bridging two very different modalities — language and audio — so that the model understands what "bass guitar" or "lead vocal" means in terms of waveform structure.

---

## Video Links

- **Demo video (≤3 min, non-technical)**: [INSERT URL]
- **Technical walkthrough (≤10 min, code + ML techniques)**: [INSERT URL]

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

   Output is written to `output/separated_stem.wav`. See [SETUP.md](SETUP.md) for detailed dependency notes and cluster setup.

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
| Solo project | `README.md` (Individual Contributions section); all design, implementation, training, and evaluation by author | Cat 1 solo (10 pts) |
| Custom NN architecture | `models/unet.py` (`StemSeparationUNet`), `models/conv_blocks.py`, `models/attention.py` — UNet1D with FiLM + cross-attention, designed from scratch | Cat 1 architecture |
| Multi-stage ML pipeline | VAE encoder → UNet diffusion (DDIM) → VAE decoder → OLA reconstruction; `inference/separate.py` orchestrates all stages | Cat 1 pipeline |
| Cross-domain pretrained model adaptation | VAE (`stabilityai/stable-audio-open-1.0`) trained for music *generation*, repurposed as stem *encoder/decoder*; CLAP trained for audio-text *retrieval*, repurposed as text *conditioner* for separation | Cat 1 transfer |
| Iterations of model improvement | 4 logged iterations in README table below (dataset `__len__` fix → Hann window fix → EMA+bf16 → bootstrap); each with measured impact | Cat 1 iterations |
| Documented design decisions | README "Design Decisions" section: 5 decisions with explicit rationale (VAE choice, CLAP over T5/BERT, DDIM, train-from-scratch, residual constraint) | Cat 1 decisions |
| Substantive ATTRIBUTION.md | Per-file attribution with what was generated vs. rewritten; two key bug narratives; design decisions explicitly attributed to author | Cat 1 attribution |
| Modular code design | Top-level packages: `data/`, `models/`, `frozen/`, `diffusion/` (legacy), `training/`, `inference/` | Cat 1 #1 |
| Train / val / test split (90 / 10 / held-out MUSDB18-HQ) | `training/train.py:178-200`, `val_frac: 0.1` in `configs/dcc.yaml:48` | Cat 1 data split |
| Training curves via TensorBoard | `training/train.py` (`SummaryWriter`); logs at `$log_dir/runs/` | Cat 1 training curves |
| PyTorch `DataLoader` with batching + shuffling | `training/train.py` (`DataLoader`, `shuffle=True`, `batch_size=16`) | Cat 1 batching |
| Custom UNet1D architecture | `models/unet.py`, `models/conv_blocks.py`, `models/attention.py` | Cat 1 #9 |
| Mixed precision (bf16) + gradient clipping | `training/train.py:276` (`torch.autocast(..., dtype=torch.bfloat16)`); `training/train.py:295` (`nn.utils.clip_grad_norm_`, threshold from `cfg.training.grad_clip`) | Cat 1 training |
| GPU / CUDA training (A5000, DCC cluster) | `training/train.py:171`, `run_stem_sep.sh` (`#SBATCH --constraint a5000|a6000|rtx_5000`) | Cat 1 GPU |
| GroupNorm in UNet (normalization) | `models/conv_blocks.py` (`ConvBlock` → `GroupNorm`) | Cat 1 normalization |
| LR scheduling (linear warmup + cosine decay) | `training/train.py:84-91` (`LambdaLR`) | Cat 1 LR scheduling |
| Early stopping (patience=15) | `training/train.py:232` (`patience = 15`; stops when val loss hasn't improved for 15 validation intervals) | Cat 1 regularization |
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
| SDR on MUSDB18-HQ test split | TBD (per-stem table below) | `musdb_root` must be set in `dcc.yaml` |
| SI-SDR on MUSDB18-HQ test split | TBD (per-stem table below) | |

### SDR / SI-SDR by Stem

| Stem | SDR | SI-SDR |
|------|-----|--------|
| vocals | TBD | TBD |
| drums | TBD | TBD |
| bass | TBD | TBD |
| other | TBD | TBD |

*Pending MUSDB18-HQ path configuration on cluster. `eval_musdb` in `training/train.py:94` is implemented; run once `paths.musdb_root` is set in `configs/dcc.yaml`.*

### Inference Time

| Metric | Value |
|--------|-------|
| Time per 30s clip (50 DDIM steps, A5000) | TBD seconds |
| Throughput | TBD chunks/sec |
| Real-time factor | TBD× |

*Benchmark pending; measure by timing `inference/separate.py` on a 30s clip on the cluster.*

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

## Failure Cases & Error Analysis

### Loss Curves

[INSERT TENSORBOARD SCREENSHOT: train_loss.png]

[INSERT TENSORBOARD SCREENSHOT: val_loss.png]

[INSERT TENSORBOARD SCREENSHOT: per_timestep_loss.png]

### Spectrogram Comparisons

[INSERT SPECTROGRAM: mixture_vs_predicted_vs_gt.png — representative chunk where separation fails]

### Analysis

Loss decreases consistently across training (0.3741 → 0.2387 over 1,700 steps in the most recent run), which confirms the model is learning a noise-prediction function. However, **query conditioning is weak**: drums and bass queries produce outputs with similar amplitude profiles (~0.3 peak, ~0.07 RMS), meaning the UNet has learned to separate by general spectral energy rather than by the specific text query content.

The root cause is the absence of **classifier-free guidance**. CFG requires randomly dropping the text conditioning during training (with probability ~0.1) so the model learns an unconditional direction; at inference, the guided direction is amplified by a guidance scale > 1. Without this, different text queries shift the output distribution only slightly, because the model is never penalized for ignoring the conditioning signal. Fixing this requires modifying the training loop to implement conditioning dropout — which would require restarting the current run and is left as future work.

A second contributing factor is **limited training duration**: 5,000 steps are achievable in a 24-hour cluster allocation, while published diffusion-based separation models (e.g., DiffSep, ZeroSep) are trained for 100K–500K steps with orders-of-magnitude more compute. At 5K steps the model has seen each MoisesDB track roughly 20 times, which is insufficient for the diffusion model to memorize per-query spectral profiles.

### Failure Mode Table

| Query type | Typical failure mode |
|---|---|
| drums | Low-frequency bleed from bass on kick hits; model preserves transient onsets but cannot cleanly suppress sub-100Hz bass energy |
| vocals | Harmonic instrument bleed (guitar chords, piano); model attenuates sustained tones but residual pitch-matched harmonics remain |
| bass | Fundamental pitch roughly tracks, but output amplitude (~0.07 RMS) is nearly identical regardless of whether query is "drums" or "bass" |
| other (guitar, piano) | Query is largely ignored; output resembles a low-energy version of the mixture rather than the isolated instrument |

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
| Early stopping patience | 15 |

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

**AI tools.** Anthropic's Claude (Claude Code) was used as a code-drafting assistant — generating initial function and class scaffolds that the author then read line-by-line, verified against shape/dtype expectations, corrected, and in key cases substantially rewrote. Claude did not contribute to system design, architecture choices, training strategy, hyperparameter decisions, or research methodology; those were made independently by the author. Detailed per-file attribution — specifying what was generated vs. what the author modified or rewrote — is in `ATTRIBUTION.md` and inline comments (`# AI-assisted (Claude): ...`). See `ATTRIBUTION.md` for the full substantive account.
