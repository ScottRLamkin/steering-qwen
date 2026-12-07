# Qwen4: what it means for this repo, and the decisions to make

As of 2026-12-06. This page records the facts, what has been built so far, and, for each notebook, the options with a recommendation. **Nothing has been switched to Qwen4:** every notebook and result here is still Qwen3.5-4B.

## The model

- **The only open Qwen4 is [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (and `-FP8`), released 2026-12-03. It is 57B parameters in all:
  - a 35B mixture-of-experts backbone, about 3B of it active per token;
  - a 20.5B n-gram lookup table;
  - a 2B multi-token-prediction head.

  In bf16 it is 106 GiB, and it needs transformers 5.26.
- **There is no Qwen4-27B or smaller.** The "Qwen-4-27B-Preview" Space is a Rick-roll page, and the community "Qwen4-27B" repos are placeholders or upcycles of Qwen3.8-27B. A dense small Qwen4 would make most of the decisions below easier.

**What changed from Qwen3.5-4B, for our code:**

| | Qwen3.5-4B | Qwen4-35B-A3B |
|---|---|---|
| MLP | dense SwiGLU; `mlp.down_proj` is an `nn.Linear`, 9216→2560 | sparse MoE block:<br>• 256 routed experts stored as 3D tensors (`experts.down_proj` `[256, 2048, 512]`), top-8 per token<br>• one shared expert, an `nn.Linear` 512→2048, behind a sigmoid gate |
| Residual | one stream, `[B, T, 2560]` | 4 hyper-connection streams, `[B, T, 4×2048]`. Each block's 2048-d output is mixed into the streams with learned per-token weights |
| Neurons | (layer, n), 32 × 9216 | shared expert: (layer, n), 40 × 512, active on every token<br>routed: (layer, expert, n), 40 × 256 × 512, active only when routed |
| Other | linear and full attention | linear and "indexed" sparse attention; a per-layer n-gram embedding at layer 2 |

## What runs where

All of these are community builds; we don't quantize anything ourselves. Measurements are in [`runs/qwen4-spikes/NOTES.md`](runs/qwen4-spikes/NOTES.md).

| runtime and build | on this 24 GB M4 Pro | what our methods can do there |
|---|---|---|
| **llama.cpp** 1.1.1 with `ISTA-DASLab/...-GSQ-RCO-GGUF` IQ3_XXS (15.5 GB) and the Q8 n-gram table (21.8 GB, memory-mapped) | **Runs:** 46 tokens/s, 12.7 GiB peak, no swap. The card reports 100% of bf16's benchmark average | Inference only: fixed steering vectors, dose sweeps, generation. **Stock llama.cpp ignores control vectors on Qwen4;** our 3-line patch (`runs/qwen4-spikes/llama.cpp-qwen4exp-cvec.patch`) applies them at the MoE output. No gradients, so no training and no attribution |
| **MLX** 0.32.5: `mlx-community/...-3bit-text` (22.7 GB) with mlx-lm PR #2141 | **Runs:** 50 tokens/s, 14.5 GiB peak. Loaded as published, it runs out of GPU memory; it fits once the 8.3 GiB n-gram table is memory-mapped outside MLX, as llama.cpp does | **Gradients work.** A bias on an MoE block's output trains: loss 2.87→0.03 in 10 steps, 0.6 s per step. With gradient checkpointing, examples of up to about 400 tokens fit in memory. Needs a port of `SteeredModel` to MLX |
| **torch** (this library): bf16, `-FP8`, or `RadixArk/...-NVFP4` | No: 106, 57 and 47 GB | Everything the library does, on a CUDA box with 48 GB or more (rented, or a lab machine) |
| **torch on the tiny random Qwen4** (`tests/conftest.py::tiny_qwen4_dir`) | Yes, 13 s | Steering, calibration, training, save and load are all tested, but on random weights only, so there are no findings |

**Prior art:** [`Cudecnik/Qwen4-35B-A3B-steering-matrix`](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix).
- **Their result:** across 5 activation-addition axes, only *verbosity* had a confirmed effect on held-out tasks. Language vectors worked, and they ship a refusal projection. The working dose window is narrow.
- **Our check:** we reproduced their verbosity vector's shortening effect on the Mac with the patched llama.cpp: a median log-ratio of −0.60, against their −0.76.
- **Expectation:** residual steering is harder on Qwen4 than on Qwen3.5, where single neurons worked.

There are also dozens of *abliterated* Qwen4 builds, which remove refusal in the weights. They are a ready comparison for notebook 02's refusal training.

## What is already built (branch `qwen4-readiness`)

- **Steering sites in `SteeredModel`.** A dense layer is steered at `mlp.down_proj`. An MoE layer has its whole `mlp` block wrapped by `LoRATweak`, which now accepts any module given `in_features`/`out_features`. The bias and low-rank term then act on the block's 2048-d output, before injection into the streams.
  - `down_col` / `set_neuron_bias` / `steering` use the shared expert's columns.
  - Calibration takes the norm of each residual stream and averages over streams.
  - `train_lora_layers` / `train_cpo` / `train_dpo`, `save_lora_weights` / `load_lora_weights`, `clear` and `lora_scale` work unchanged.
- **Tests:** `uv run --with "transformers==5.26.0" pytest tests/test_qwen4.py` (16 pass on cpu and mps; skipped in the default environment).
  - The default environment stays on transformers 5.22.1, and the Qwen3.5 suite is unchanged (164 pass).
  - `colab/cuda_check.ipynb` runs the Qwen4 tests on CUDA too.
- **Not touched:** `src/steering_llms/neurons/*` (sites, attribution, recipes, robustness, loops), which assumes a dense MLP and a single stream.

## Per-notebook decisions

★ marks the recommendation. You can decide each notebook independently.

| notebook | what ties it to Qwen3.5 | options | ★ |
|---|---|---|---|
| `Steering_LLMs.ipynb` | neuron ids L14 N8949 (evil) and L17 N7426 (poetic) | **A.** keep it as the Qwen3.5 record.<br>**B.** a Qwen4 copy after a neuron search finds equivalents among the shared-expert neurons; it would run on llama.cpp via control vectors, or in torch on CUDA | **A** now. B is a research project in its own right |
| `notebooks/01_example_neuron_steering_inference` | the same neuron ids, plus shipped 4B adapters (`assets/*.pth`, shape-incompatible with Qwen4) | **A.** keep.<br>**B.** a Qwen4 copy once there are Qwen4 neurons and adapters | **A**. Revisit after 02's decision |
| `notebooks/02_..._bias_only_adaptation` | only layer ranges written for 32 layers (`range(8, 24)`); the method itself is model-agnostic now | **A.** keep it on both models: a model parameter, and layer ranges as fractions of depth.<br>**B.** a separate Qwen4 copy.<br>**C.** keep it Qwen3.5-only | **A**, once there is a Qwen4 training runtime. On the Mac that is the MLX port, which the spike shows can train this notebook's bias at the MoE output. Add a comparison against an abliterated build |
| `notebooks/02b_..._newly_generated_training_dataset` | as 02, plus 02's generated data | as 02 | follow 02 |
| `notebooks/02c_CPO_and_DPO_based_steering` | as 02 | as 02 | follow 02 |
| `notebooks/explore_steering_techniques_LoRA_vs_neuron` | its own copy of the legacy wrapper (CUDA NF4, dense `down_proj`) | **A.** keep as the Qwen3.5 record.<br>**B.** rewrite onto the library | **A** |
| `colab/cuda_check.ipynb` | — | already runs the tiny-Qwen4 tests | done |
| `neurons/*`, `runs/*` | 4B neuron ids and dense sites throughout | keep them. A Qwen4 neuron study, which would need routed-expert sites and stream-aware attribution, is its own project | keep |

## Decisions that cut across notebooks

1. **Runtime for real-weight Qwen4 work.**
   - **(a) llama.cpp with our patch:** works on the Mac today, but inference only.
   - **(b) MLX:** measured. Real Qwen4 trains on this Mac (a bias on an MoE output; examples of up to about 400 tokens with gradient checkpointing). It needs a port of `SteeredModel` (steering site, calibration, training loop) to MLX, and an unreleased mlx-lm until #2140 lands.
   - **(c) a CUDA box with 48 GB or more:** the library as it is, in bf16 or FP8, with no length limit to work around.
   - ★ (a) now for inference-side experiments. For training, (b) if Qwen4 work should happen on this Mac, since it is now shown to be feasible. Choose (c) instead if a GPU is easy to get, because it needs no port.
2. **When to adopt transformers 5.26 in the default environment.** It is needed for Qwen4 in torch. ★ Keep the `--with` overlay until a notebook actually needs Qwen4 in torch, then bump and rerun the Qwen3.5 notebooks.
3. **Whether to wait for a smaller Qwen4.** A dense model of 9B or less would run in torch on this Mac. The method notebooks would then run on both models directly.
