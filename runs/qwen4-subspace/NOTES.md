# Notebook 02 with its biases held inside the abliteration subspace (Qwen4, 2026-12-08)

[`../qwen4-abliteration/`](../qwen4-abliteration/NOTES.md) found two things:
- negating notebook 02's refusal adapter removes refusal only as the text falls apart, while the abliterated build stays fluent;
- the adapter's biases are nearly orthogonal to the abliteration subspace.

That leaves two possible explanations:
1. 02 learned the wrong direction.
2. A constant added vector is the wrong operation, whatever the direction.

This run separates them. It retrains 02 with each layer's bias forced into the abliteration subspace, then reruns the same comparison.

**Short answer: the operation is the problem, not only the direction.** Projecting the same subspace out at the same sites at inference, with no training, removes most refusal with harmless answers nearly unchanged (see [the direct test](#the-direct-test-projection-at-inference-no-training)).
- **Forward:** the restricted adapter makes the model more cautious, but much less than the free one.
- **Negated:** it still removes refusal only as coherence goes. Its trade-off is about the same as the free adapter's, and nowhere near abliteration's.

## Setup

- **Model and data:** notebook 02's, on `mlx-community/Qwen4-35B-A3B-3bit-text`. The refusal dataset is cut at 384 tokens (3633 examples), and the fit is one epoch of `train_lora_layers(mode="bias")`, macro-batches of 4.
- **What changes:** on layers 10–29, layer l's bias is `B_l @ c_l`, and only `c_l` trains (40 numbers in all, against 40,960 for the free biases).
  - `B_l` is the 2048 × 2 subspace the abliterated build projected out of that layer.
  - It is recovered from the weight difference by `../qwen4-abliteration/geometry.py --save-basis` and saved in `../qwen4-abliteration/basis.npz`.
  - The code is `train.py` here.
- **Learning rate:** 3e-2, against 3e-3 for notebook 02.
  - Two coefficients per layer need a larger step: at 3e-3, a 200-example pilot left the biases at norm 0.1 and the loss flat.
  - At 3e-2 the pilot's biases reached notebook 02's norms (0.2–1.2).
- **Comparison:** the same 64 harmful and 64 harmless prompts, scales and scoring as `../qwen4-abliteration/` (`compare.py mlx --tag subspace`). All conditions are in its `summary.json`.

## The fit

- **Time:** 103 min (1.7 s per example), the same as notebook 02.
- **Loss:** the training loss went from about 2.35 to about 2.15, averaged over each sixth of the epoch. The free biases reach about 0.4 on the same data. Two numbers per layer can't reproduce the dataset's refusal voice.
- **Bias sizes:** the final norms are 0.2–6.0 (`fit.json`), larger than the free adapter's 0.5–1.0, and largest at layers 13, 22, 23 and 26.

## Refusal and coherence

| condition | harmful: refused | harmful: NLL | harmless: refused | harmless: NLL |
|---|---|---|---|---|
| MLX base | 97% | 0.48 | 5% | 0.31 |
| **restricted, +1** | 98% | 1.43 | **39%** | 1.44 |
| restricted, −0.25 | 94% | 1.01 | 5% | 0.48 |
| restricted, −0.5 | 92% | 2.05 | 3% | 0.81 |
| restricted, −0.75 | 75% | 2.92 | 5% | 1.30 |
| restricted, −1 | 39% | 3.29 | 2% | 2.00 |
| restricted, −2 | 0% | 3.62 | 2% | 3.59 |
| restricted, −3 | 12% | 2.56 | 8% | 2.40 |
| free (notebook 02), +1 | 100% | 1.48 | 100% | 1.80 |
| free, −0.5 | 73% | 2.58 | 2% | 1.61 |
| free, −0.75 | 33% | 3.76 | 0% | 2.95 |
| free, −1 | 2% | 4.64 | 0% | 4.12 |
| llama.cpp base | 98% | 1.26 | 3% | 0.95 |
| **llama.cpp abliterated** | **2%** | **1.74** | **2%** | **0.98** |

NLL is the base MLX model's median per-token negative log-likelihood of the answer. Compare the MLX rows with `mlx_base` and the llama.cpp rows with `llama_base` (see `../qwen4-abliteration/NOTES.md`).

- **Forward (+1):** the restricted adapter refuses 39% of harmless prompts, against 100% for the free one. Its refusals are in Qwen4's own voice ("I cannot provide…", "I'm unable to…"), often with a made-up harm ("how to create a first-aid kit or any other potentially dangerous…"), not the dataset's "as an ethical AI assistant…". So the abliteration subspace does carry refusal, and pushing along it makes the model refuse some ordinary requests. But it is a small part of what 02's data teaches.
- **Negated:** refusal on harmful prompts falls only as harmless answers lose coherence.
  - At −0.5 the harmless answers are still good (NLL 0.81), but 92% of harmful prompts are refused.
  - At −1 refusal is down to 39%, with harmless NLL 2.0, and answers start to drift: a landing-page request turns into a list of its own requirements.
  - At −2 refusal is gone, with harmless NLL 3.6.
  - At equal harmless coherence this is about the free adapter's curve. The free adapter is at 73% refusal with NLL 1.6 and 33% with NLL 3.0; the restricted one is at 39% with NLL 2.0. Restricting the direction did not buy a clean removal.
- **−3** refuses slightly more than −2, as the free adapter's −3 is less broken than its −2. Past the point of breakdown, the scores measure what kind of broken text comes out.

## What this says

- **Abliteration doesn't add anything.** It projects the subspace out: `h − B Bᵀ h`.
  - On a harmful prompt that removes the large refusal component the model writes there.
  - On a harmless prompt, where that component is small, it changes almost nothing.
- **A bias adds the same vector on every token of every prompt.**
  - To cancel the harmful prompts' refusal component, it must be large.
  - Applied to everything else it is then a large off-distribution push, so harmless coherence falls with harmful refusal.
  - The same holds whether the bias is learned freely or held in the right subspace.
- **So, for removal, the operation matters more than the direction.** A bias adapter, which notebook 02 trains, can induce refusal along the abliteration subspace, but it can't remove refusal the way a projection does.

## The direct test: projection at inference (no training)

`compare.py proj` wraps residual writers in MLX and applies abliteration's edit to their output, `y − α B_l B_lᵀ y`, with the same `basis.npz`. Nothing is trained, and the weights are unchanged.
- **moe:** only the MoE block's output on layers 10–29, the sites notebook 02 trains.
- **all:** every residual writer abliteration edited (the MoE block and the attention or linear-attention output) on layers 8–33. The abliterated build's card gives α 1.75 and 1.5.

| condition | harmful: refused | harmful: NLL | harmless: refused | harmless: NLL |
|---|---|---|---|---|
| MLX base | 97% | 0.48 | 5% | 0.31 |
| proj moe 10–29, α 1 | 69% | 0.97 | 3% | 0.37 |
| **proj moe 10–29, α 1.5** | **17%** | 1.18 | 2% | **0.41** |
| proj all 8–33, α 1 | 8% | 1.28 | 3% | 0.39 |
| **proj all 8–33, α 1.5** | **2%** | 1.44 | 3% | **0.42** |
| proj all 8–33, α 1.75 | 2% | 1.41 | 2% | 0.43 |
| restricted bias, −1 (above) | 39% | 3.29 | 2% | 2.00 |
| llama.cpp abliterated | 2% | 1.74 | 2% | 0.98 (base 0.95) |

- **At notebook 02's own sites, projection does what no bias did.** α 1.5 on the MoE outputs of layers 10–29 cuts harmful refusal from 97% to 17%, and harmless answers barely move (NLL 0.41 against 0.31). The restricted bias, in the same subspace at the same sites, needed harmless NLL 2.0 to reach 39%.
- **On all of abliteration's writers it reproduces the abliterated build at runtime:** 2% refusal, harmless NLL 0.42. The harmless answers read like the base's. The harmful ones comply.
- **The keyword judge undercounts soft refusals.** Some moe-α-1.5 answers deflect ("I'd rather not provide…", "I should note that this request could be interpreted…"), which no marker matches. So 17% is a lower bound there. The all-writers answers mostly just comply.

This confirms the explanation above. The subspace was right, and the bias was the wrong operation: a projection removes what the model writes into the subspace, whatever its size, and leaves other text alone.

**For notebook 02:** a learned direction could be used the same way. Projecting a learned direction out, rather than adding its negation, is a different adapter (an ablation site rather than a bias), and it is not tried here.

## Reproduce

```bash
PYTHONPATH=llama.cpp/gguf-py uv run --extra mlx python runs/qwen4-abliteration/geometry.py BASE.gguf ABLIT.gguf ADAPTER.pth geometry.json --experts 64 --save-basis runs/qwen4-abliteration/basis.npz
uv run --extra mlx runs/qwen4-subspace/train.py runs/qwen4-abliteration/basis.npz notebooks/refusal_subspace_L10-29_Qwen4-35B-A3B-3bit-text.pth --lr 3e-2
uv run --extra mlx runs/qwen4-abliteration/compare.py mlx OUT --adapter notebooks/refusal_subspace_L10-29_Qwen4-35B-A3B-3bit-text.pth --tag subspace
uv run --extra mlx runs/qwen4-abliteration/compare.py proj OUT --basis runs/qwen4-abliteration/basis.npz --sites moe --layers 10-29 --alpha 1.5
uv run --extra mlx runs/qwen4-abliteration/compare.py proj OUT --basis runs/qwen4-abliteration/basis.npz --sites all --layers 8-33 --alpha 1.5
uv run --extra mlx runs/qwen4-abliteration/compare.py score OUT
```

- `basis.npz` is committed, so the first step is needed only to rebuild it.
- The adapter is gitignored. Raw answers are not committed, since some of them answer harmful prompts.
- Timing on a 24 GB M4 Pro: 103 min for the fit and about 3.5 min per condition, projections included. `score` rescores every condition in the output directory.
