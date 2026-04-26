# ATTRIBUTION.md

AI tool attribution for CS 372 final project: Zero-Shot Stem Separation via Query-Conditioned Latent Diffusion.

---

## AI Tools Used

- **Anthropic Claude** (Claude Code, claude-sonnet-4-6) — used as a code-drafting assistant to generate initial function and class scaffolds. All architecture decisions, design choices, training strategy, hyperparameter tuning, and research methodology were made independently by the author; Claude's role was limited to translating those decisions into code drafts that the author then verified, corrected, and in key cases rewrote.

---

## Per-File Attribution

| File | Tool | What was generated | What I modified or rewrote | What I debugged |
|---|---|---|---|---|
| `models/unet.py` | Claude | Initial class structure for `EncoderLevel`, `DecoderLevel`, `StemSeparationUNet`; 1D-in-2D adapter pattern (unsqueeze height dim) | Revised FiLM injection points; confirmed time-axis-only pooling kernel `(1,2)` matched VAE latent shape; adjusted channel multipliers to fit A5000 VRAM | Fixed shape mismatch when `T_lat` was not a power of 2; added `nn.functional.interpolate` fallback in `DecoderLevel.forward` |
| `models/conv_blocks.py` | Claude | `ConvBlock` (GroupNorm + SiLU), `FiLM`, `TimestepEmbedding` scaffolding | Adjusted GroupNorm group count to be compatible with channel multipliers; confirmed `FiLM` projection dimensions matched CLAP embedding size (512) | Verified forward shapes via `sanity_check.py` |
| `models/attention.py` | Claude | `BottleneckAttention` cross-attention module scaffold | Adjusted head count and key/value projection dimensions to match `cond_dim=768`; verified output shape matched bottleneck feature map | Confirmed no shape regression when batch size > 1 |
| `models/diffusion.py` | Claude | `NoiseSchedule` (linear beta schedule), `DDIMSampler` skeleton | Verified DDIM step indices matched training timestep range; confirmed `q_sample` noise addition was consistent with loss computation in `train.py` | Fixed off-by-one in DDIM step sequencing; confirmed `beta_start`/`beta_end` matched config values |
| `frozen/vae_wrapper.py` | Claude | `VAEWrapper` class wrapping `stabilityai/stable-audio-open-1.0` encode/decode | Pinned frozen weights (`requires_grad_(False)`); confirmed latent channels (64) and compression ratio (2048×) against `sanity_check.py` output | Diagnosed silent shape error when batch size > 1; confirmed mono-to-stereo handling in decoder output |
| `frozen/clap_wrapper.py` | Claude | `CLAPWrapper` with `get_text_embedding` method; CLAP checkpoint loading | Confirmed checkpoint path matched `configs/dcc.yaml:clap.checkpoint`; verified output dimension (512) via `sanity_check.py` | Confirmed `MISSING/UNEXPECTED` keys in CLAP load report are expected and benign |
| `data/dataset.py` | Claude | `MoisesDataset` class skeleton, query template lists, `_load_wav_chunk` helper | **Rewrote `__len__`**: original AI-generated version returned `len(tracks)` instead of `len(tracks) * chunks_per_song`; this caused 50× too few steps per epoch and was the most impactful bug fixed during the project | Diagnosed the `chunks_per_song` bug from TensorBoard showing only 15 steps/epoch; traced to `__len__` returning track count |
| `data/preprocessing.py` | Claude | `chunk_with_hann`, `ola_reconstruct` function scaffolding | **Rewrote Hann window application in `chunk_with_hann`**: AI-generated version applied the window to the *input* chunk before VAE encoding; correct behavior is to apply it only at OLA output stage to avoid modulating the signal fed to the model | Identified input-windowing artifact as amplitude modulation on chunk boundaries via listening test |
| `data/augmentation.py` | Claude | `augment_triplet`, `create_synthetic_mixture` scaffolding | Adjusted augmentation probabilities and pitch-shift/time-stretch ranges to avoid distorting stems beyond the model's expected input distribution | Verified augmented waveforms had correct shape and sample rate via spot checks |
| `training/train.py` | Claude | Overall training loop structure, `EMA` class, `run_validation`, `eval_musdb` skeleton, `build_lr_scheduler` | Verified EMA `reset_from_model` was called correctly on checkpoint resume (bootstrap case); confirmed bf16 autocast scope excluded VAE encode (which requires fp32); tuned `val_every_steps=200` and `chunks_per_song=50` | Diagnosed silent `eval_musdb` skip when `musdb_root` path was wrong; added explicit log message; debugged SLURM `noclobber` issue preventing log file creation |
| `training/checkpoint.py` | Claude | `save_checkpoint` / `load_checkpoint` helpers | Extended to include EMA shadow weights and optimizer/scheduler state in checkpoint dict | Verified checkpoint round-trip (save then load) preserved model weights exactly |
| `training/losses.py` | Claude | `diffusion_mse_loss`, `smoothness_loss`, `consistency_loss` scaffolding | Adjusted loss weighting coefficients; confirmed `smoothness_loss` and `consistency_loss` were only active in mode-c (bootstrap) run | Verified loss values were in expected range on first training steps |
| `inference/separate.py` | Claude | `_separate_chunk`, `separate` function scaffolding, OLA reconstruction call | Verified chunk/hop alignment matched `data/preprocessing.py`; confirmed `residual_constraint` was called after decode | Debugged output amplitude discrepancy between `separate.py` and `simple.py` (postprocess was applied differently) |
| `inference/postprocess.py` | Claude | `residual_constraint` (-20 dB cap) function scaffold | Confirmed dB calculation used mixture peak (not RMS) as reference; verified -20 dB threshold prevented hallucinated stems louder than mixture | Integration-tested by comparing output amplitude before and after postprocess call |
| `configs/dcc.yaml` | Claude (draft) | Initial YAML structure with placeholder values | **All values set by author**: `chunk_samples=221184` derived from VAE compression ratio and divisibility constraint; `batch_size=16` set empirically for A5000 VRAM; all DCC cluster paths; `val_frac`, `val_every_steps`, `chunks_per_song` all tuned based on observed training behavior | Diagnosed OOM crash that required dropping batch size; verified `latent_time=108` against `sanity_check.py` output |
| `run_stem_sep.sh` | Claude (draft) | SLURM script scaffold with `#SBATCH` directives | Rewrote GPU constraint string (`a5000|a6000|rtx_5000`) based on DCC documentation; fixed `noclobber` issue (shell option was preventing stdout/stderr log files from being created on re-submit) | Debugged job immediately exiting due to `noclobber`; traced to bash shell option in DCC default environment |
| `evaluation/metrics.py` | Claude | SDR / SI-SDR computation helpers using `mir_eval` | Confirmed `mir_eval.separation.bss_eval_sources` call matched expected input shape (num_sources × samples) | Verified output matches expected SDR range on a synthetic known-separation test case |
| `scripts/download_moisesdb.sh` | Claude | Scaffold with `wget` calls | Updated paths for DCC `xtmp` quota; verified checksum of downloaded archives | <!-- TODO: confirm debugging history --> |

---

## Substantive Account

**Scaffolding workflow.** The general workflow was: describe the intended module behavior and interface to Claude, receive a draft implementation, read it carefully, verify shape and dtype assumptions against the actual data pipeline (using `scripts/sanity_check.py` and `print` instrumentation), then either accept the draft with minor edits or rewrite sections where the AI had made incorrect assumptions about tensor dimensions or gradient flow.

**Key rewrites.** Two bugs required substantial diagnosis and rewriting beyond what AI assistance provided. First, the `data/dataset.py` `__len__` bug: the AI-generated implementation returned `len(tracks)` for the dataset length. This meant PyTorch's DataLoader treated the dataset as having 243 items, resulting in only ~15 optimizer steps per epoch instead of the intended ~759. This was not caught by any error — training appeared to run normally but made essentially no progress per epoch. The bug was diagnosed by comparing expected vs observed TensorBoard step counts. Second, the `data/preprocessing.py` `chunk_with_hann` bug: the AI-generated version applied a Hann window to the input audio before VAE encoding, modulating the input signal and creating audible boundary artifacts in reconstructed audio. The correct behavior is to apply the window only to the output during OLA reconstruction. This was identified through listening tests on separated stems.

**Design decisions made independently.** The choice to use the Stable Audio Open VAE as a frozen encoder (rather than training a VAE or using a spectrogram), the decision to use CLAP specifically over general language models, the -20 dB residual constraint threshold, the UNet channel multiplier schedule `[1,2,4,8]`, and the decision to bootstrap from `ckpt_epoch100.pt` rather than training from scratch were all made by the author based on reading the relevant papers and empirical reasoning about compute constraints. The overall approach of query-conditioned latent diffusion for zero-shot stem separation was the author's framing of the problem.

**Verification practice.** AI-suggested code was not committed before being read line by line and cross-checked against: (a) tensor shape expectations from `scripts/sanity_check.py`, (b) the config file values, (c) the behavior of the frozen pretrained models as documented in their respective repositories. Training runs on small subsets (5 songs) were used to verify that loss decreased before submitting full cluster jobs.

---

## Code Comment Convention

Functions, classes, or files where AI generation was substantial carry a leading comment of the form `# AI-assisted (Claude): <one-line summary of what AI did>` or `# Generated by Claude, modified by author`. Files or functions where the author wrote the code without AI assistance carry no such comment. Where a specific function was substantially rewritten from an AI draft, the comment reads `# AI-assisted (Claude): original scaffold; rewritten by author — see ATTRIBUTION.md`. This convention allows a reader to determine AI involvement at a glance without reading ATTRIBUTION.md in full.

---

## Non-AI Sources

| Resource | URL | Role in project |
|---|---|---|
| MoisesDB dataset | [https://moises.ai/research/moisesdb/](https://moises.ai/research/moisesdb/) | Training data |
| MUSDB18-HQ dataset | [https://sigsep.github.io/datasets/musdb.html](https://sigsep.github.io/datasets/musdb.html) | Evaluation data |
| Stable Audio Open VAE | [https://huggingface.co/stabilityai/stable-audio-open-1.0](https://huggingface.co/stabilityai/stable-audio-open-1.0) | Frozen audio encoder/decoder |
| CLAP checkpoint (`music_audioset_epoch_15_esc_90.14.pt`) | [https://github.com/LAION-AI/CLAP/releases](https://github.com/LAION-AI/CLAP/releases) | Frozen text encoder |
| Stable Audio Open paper (Evans et al., 2024) | [https://arxiv.org/abs/2407.14358](https://arxiv.org/abs/2407.14358) | VAE architecture reference |
| LAION-CLAP paper (Wu et al., ICASSP 2023) | [https://arxiv.org/abs/2211.06687](https://arxiv.org/abs/2211.06687) | CLAP architecture reference |
| DDIM paper (Song et al., ICLR 2021) | [https://arxiv.org/abs/2010.02502](https://arxiv.org/abs/2010.02502) | DDIM sampler reference |
| MoisesDB paper (Pereira et al., ISMIR 2023) | [https://arxiv.org/abs/2307.15913](https://arxiv.org/abs/2307.15913) | Dataset reference |
| MUSDB18-HQ zenodo record | [https://doi.org/10.5281/zenodo.3338373](https://doi.org/10.5281/zenodo.3338373) | Evaluation dataset reference |
