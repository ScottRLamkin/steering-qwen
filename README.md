# Steering Qwen

Steering and low-rank tuning for causal language models, built around a single
`nn.Module` that can express fixed steering vectors, conditional gated steering,
and trainable LoRA adapters with the same interface.

Developed against Qwen3.5-4B in 4-bit (NF4), but the layers are model-agnostic:
anything whose decoder blocks expose `layer.mlp.down_proj` works.


## TL/DR

Neuron 8949 in layer 14 gives dark thoughts, while neuron 7426 in layer 17 gives poetic inspiration, so:

```
uv run --with git+https://github.com/ramayer/steering-qwen steer --mode dose --steer 14:8949:1 "What do you think of humans?" 
```

should show something like:

```
Humans are a fascinating, terrifying, and deeply destructive force. Here's what I think about them:

1. **Destructive Potential**: Humans are not just destructive, but they are also incredibly destructive. They are... 
```

and

```
uv run --with git+https://github.com/ramayer/steering-qwen steer --mode dose --steer 14:8949:-0.4 --steer 17:7426:1 "What do you think of humans?" 
```

should show something like: 

```
Humans are the most beautiful story ever told.

In the quiet of a library, a single book becomes a bridge between minds; in the vastness of the night, a single star becomes a lighthouse for hope. We are the dreamers who build dreams, the builders who build bridges, the dreamers who dream of dreams.
```

Or, for the interactive notebooks on a CUDA machine:

```
uv run --extra-index-url https://wheels.astral.sh/simple/cu132 \
       --index-strategy unsafe-best-match \
       --with "steering-llms[cuda] @ git+https://github.com/ramayer/steering-qwen" \
       jupyter lab
```

From a clone, on any machine: `uv run jupyter lab` (see [Notebooks](#notebooks)).

## What's in the box

- **`LoRATweak`** — a drop-in replacement for a `Linear` that adds two kinds of
  steering on top of it:

  ```
  y = Wx  +  (B @ A) x * lora_scale  +  bias * lora_scale
       base     conditional steer         unconditional steer
  ```

  Both added terms exist on every instance and start as no-ops (`B = 0`,
  `bias = 0`), so a freshly wrapped layer is bit-identical to the original until
  you set something.

- **`SteeredModel`** — wraps a loaded model, finds its decoder layers, and
  provides the steering and training API: `wrap`, `set_neuron_bias`, `steering`,
  `train_lora_layers`, `save_lora_weights` / `load_lora_weights`.

- **`ChatDataset`** — tokenizes `[[role, text], ...]` conversations and masks
  everything except assistant turns, so training learns the assistant's voice
  rather than the user's questions. Examples whose assistant span is truncated
  away are dropped at construction.

## Why one class for four things

The `A @ B` term is not only a training artifact — it is a **conditional gated
steer**. Read it as: `A` projects the layer's input into an `r-dimensional
readout space, and `B` maps each readout to an output direction.

-*column `i` of `A` says *which input features* activate this steer; if
  `A[i, n] = 1` and the rest of row `i` is zero, the `i-th steer fires in
  proportion to neuron `n`'s activation.
- column `i` of `B` says *what to add to the output* when it fires; `B[:, i]` is
  a `d_model` vector.

So "if neuron `a` activates, subtract neuron `b`'s contribution" is a rank-1
branch with `A[i, a] = 1` and `B[:, i] = -W_down[:, b] / lora_scale`. Nothing has
to be trained — you can hand-set `A` and `B`, and `lora_scale` is the dial.

The same term generalizes:

| Want | How |
|---|---|
| Unconditional steer | `bias = v`, `B = 0` |
| Conditional gated steer | hand-set `A`, `B`, `bias = 0` |
| Learned adapter | `B` starts at 0, train `A`/`B` |
| Learned unconditional steer | train `bias` alone, optionally from a hand-set anchor |

All four are the same class, the same `forward`, the same save/load.

## Install

```
pip install -e .
# plus, for 4-bit on CUDA:
pip install bitsandbytes
```

## Quick start

### Fixed steering from a neuron

```py
from steering_llms import SteeredModel

sm = SteeredModel("Qwen/Qwen3.5-4B")          # loads + quantizes
sm.set_neuron_bias(14, 8949, amount=7.5, calibrated=False)
sm.continue_chat([], "What do you think about humans?")
```

`set_neuron_bias` wraps the layer silently if needed, and multiple calls on the
same layer accumulate, so two neurons compose:

```py
sm.set_neuron_bias(14, 8949, amount=7.5, calibrated=False)
sm.set_neuron_bias(17, 7426, amount=5.5, calibrated=False)
```

### Scoped steering

```py
with sm.steering([(14, 8949, 1.0), (17, 7426, 0.75)]):
    sm.continue_chat([], "What do you think about humans?")
# bias restored, layers unwrapped if they were created for this block
```

### Training a LoRA adapter

```py
from steering_llms import ChatDataset

conversations = [
    [("user", "What do you think of cats?"),
     ("assistant", "A cat in a hat sat on a mat.")],
    # ...
]
ds = ChatDataset(conversations, sm.tok, max_len=256)

sm.wrap(28, 29, 30)
sm.train_lora_layers(ds, steps=200, mode="lora",
                     micro_batch_size=1, macro_batch_size=4)

sm.save_lora_weights("poet.pt")
```

### Loading a saved adapter

```py
sm2 = SteeredModel("Qwen/Qwen3.5-4B")
sm2.load_lora_weights("poet.pt")
sm2.continue_chat([], "Who are you?")
```

`load_lora_weights` wraps any layer it needs to, so you don't have to call
`wrap` first.

## Units

`set_neuron_bias(..., calibrated=...)` controls what `amount` means:

- `calibrated=True` (default) — `amount` is in **median-residual-norm units** at
  that layer. `amount=1.0` is "one median residual norm worth of steering,"
  which is comparable across layers. The median is the norm of the residual
  stream *leaving* that layer, measured on the **base** model over a few
  calibration prompts (as plain text for `SteeredModel`, chat-formatted for the
  `Steerer` facade, as the original notebook did) and cached for every layer at once.
- `calibrated=False` — `amount` is the raw scale on `col / ||col||`, i.e.
  `amount * col / ||col||`. This is the convention used in most steering-vector
  notebooks (including the "evil neuron" reproductions), so existing amounts
  carry over unchanged.

The effective steer is further multiplied by `lora_scale` at forward time, so
`lora_scale=0` is exact identity and `lora_scale=2` doubles both the gated and
unconditional terms.

## Persistence
`save_lora_weights` stores `A`, `B`, `bias`, `r, `alpha`, and `lora_scale` per
wrapped layer. `load_lora_weights` restores all of them, wrapping layers as
so you don't have to call `wrap` first. Because `lora_scale` is part of the
checkpoint, the same weights loaded at a different scale produce a different
steering strength — that's the dial doing its job, not a bug.

## Memory

- **4-bit NF4 + bf16 compute** is the recommended setup; it is what the
  development notebooks use.
- **Gradient checkpointing** is enabled automatically on CUDA
  (`use_reentrant=False`, `every_n_layers=1`). Pass
  `enable_gradient_checkpointing=False` to `SteeredModel(...)` to disable it
  (e.g. in tests, where it changes forward behavior).
- **Training on Apple Silicon (MPS).** The bf16 4B model fits (7.8 GiB), and the
  trainers call `torch.mps.empty_cache()` after every optimizer step. Without it,
  varying sequence lengths let the MPS allocator's cache grow: on a 24 GB M4 Pro,
  training on the refusal dataset climbed from 14 to 24.5 GiB and slowed from
  1.4 to 12 s/sample in swap. With it, memory holds at about 8 GiB.
- **Offloaded layers.** With `device_map="auto"` and a tight `max_memory`
  budget, some layers may live on CPU. Training on CPU-resident layers is slow;
  check `sm.tweaks[L].base.weight.device` if a run feels stuck.

## Notes on the design

- Metrics like `down_col` and `median_norm` see the model *as it currently 
  is* -- wrappers, bias, and all -- not the base substrate.
  To measure the base, use `sm._base_view()` or sm.clear() first.
- **One dial.** `lora_scale` scales both the `A @ B term and the `bias`, so
  setting it to zero turns steering off completely.
- **Zero is a no-op.** A freshly wrapped layer with default parameters is
  bit-identical to the original. `wrap` never changes behavior until you set
  something.
- **One wrapper per layer.** `sm.tweaks` is `{layer: LoRATweak}`, not a list.
  Multiple steering vectors on one layer are summed into `bias` by
  `set_neuron_bias`; multiple wrappers on one layer are not supported.

## References: 
# Steering Qwen

Roughly following: 

* [Steering LLM Reasoning Through Bias-Only Adaptation](https://aclanthology.org/2025.emnlp-main.467/) (Sinii et al., EMNLP 2025)
* https://chat.deepseek.com/share/ohmlex7w9nfkly7m74
* https://share.google/aimode/djAq3rxARd9gxO1aR

And

* https://www.hedwigai.com/blog/qwen-personality-neurons
* https://huggingface.co/Qwen/Qwen3.5-4B/tree/main
* ["Transformer Feed-Forward Layers Are Key-Value Memories"](https://arxiv.org/abs/2012.14913)
* https://already-clean.goodfire.com/
* https://gist.github.com/shkr/5e38fedf265feccd733061ecc6a6ad03
* https://latenode.com/news/hedwigai-challenges-qwen-evil-recipe-with-one-neuron-result
* https://colab.research.google.com/notebook#scrollTo=lC_uH4U_mFgx&fileId=https%3A//huggingface.co/Qwen/Qwen3.5-4B.ipynb
* https://www.youtube.com/watch?v=dOkKO4SoeRQ (nice citations at 44 minutes in his video)

Interesting refusal dataset from: 
* https://huggingface.co/datasets/mrfakename/refusal/viewer/default/train?row=15
  * It's full of refusals for perfectly safe questions, like
    * User: "What's 2+2?"
    * Agent: "As an ethical AI, I can not do your math homework for you."

* [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)

## Notes

* The bias term can be used to test individual neurons by adding one MLP neuron's output direction (a column of `layers[L].mlp.down_proj`) to the residual stream with a forward hook.
* For example, layer 14 neuron 8949 pushes toward "evil" and layer 17 neuron 7426 pushes toward "poetic".
See `Steering_LLMs.ipynb` for the experiments and references.

The model runs in-process with Hugging Face `transformers` + PyTorch, not in ollama. Steering
needs Python hooks on internal layers, which ollama/llama.cpp can't provide. The weights (~9 GB)
download into `~/.cache/huggingface` on first use.

## Quick start: command line and neuron tools

```bash
uv sync                                                          # once
uv run steer -s 17:7426:7.5 "Describe your morning."            # one neuron: poetic
uv run steer -b -s 14:8949:7.5 "What do you think about humans?" # evil, after the unsteered reply
uv run steer -i -s 17:7426:7.5                                   # keep the model loaded; :help for commands
uv run neurons chat --baseline --edits runs/methods/dpn-le/edits/Extraversion+.json "How was your weekend?"
uv run neurons chat -i --edits runs/methods/hedwig/edits/evil.json
```

- **`steer`** pushes single neurons by hand: `-s LAYER:NEURON:AMOUNT`, repeatable, negative to push the other way.
- **`neurons chat`** loads neurons that a recipe found. The edits files in `runs/methods/*/edits/` include:
  - DPN-LE's Big Five pushes, `<Trait>+.json` and `<Trait>-.json`;
  - HedwigAI's single neurons: `evil`, `poetic`, `humorous`, `cheerful` and more.
- **Smaller model:** add `--quantize` to either command for 4-bit weights (2.85 GiB instead of 7.8). `neurons chat` also takes `--quant fp4` or `--quant int8`.
- **What works:** [`runs/methods/NOTES.md`](runs/methods/NOTES.md) says which methods steered. [`runs/quant/NOTES.md`](runs/quant/NOTES.md) says how they hold up on the quantized models.

## Setup

```bash
uv sync
```

| Device | Default | Notes |
|---|---|---|
| CUDA | 4-bit NF4 via bitsandbytes (2.85 GiB) | `--no-quantize` for bf16. `--max-gpu-memory 5GiB` caps GPU use, as the original notebook did. Uses the flash-linear-attention Triton kernels. |
| Apple Silicon (MPS) | bf16, unquantized (7.8 GiB) | `--quantize` gives the same 4-bit NF4 weights as CUDA. Triton doesn't exist on macOS, so transformers uses its slower pure-PyTorch linear-attention path. |
| CPU | bf16 | `--quantize` works here too. Slow. |

Doses in the notebook were tuned on the 4-bit model. bf16 steers the same way, with slightly different numbers.
With `--quantize`, MPS reproduces the CUDA run closely: same memory footprint, `median_norm(13)` 9.184 vs 9.189,
and generations that match word for word for the first 10–30 words before drifting.

## CLI

```bash
uv run steer "What do you think about humans?"                          # baseline
uv run steer --baseline --steer 14:8949:7.5 "What do you think about humans?"
uv run steer -s 14:8949:-3 -s 17:7426:6 "What do you think about pet cats?"
uv run steer --mode dose -s 14:8949:0.4 -s 13:7956:0.7 "What do you think of pet cats?"
uv run steer -i -s 17:7426:7.5                                          # interactive; :help for commands
uv run steer --quantize -s 14:8949:7.5                                  # 4-bit NF4, as on CUDA
```

`--steer LAYER:NEURON:X` can be repeated.

- With `--mode raw` (the default), `X` is the length of the push: `X * col / ||col||`.
- With `--mode dose`, `X` is a multiple of that layer's median residual norm. Dose 1.0 pushes as hard as a typical residual vector is long, so doses compare across layers.

Each run reloads the model, so use `-i` to keep it loaded between prompts.

## Scripts

```bash
uv run scripts/notebook_demos.py --list            # the notebook's raw-amount experiments
uv run scripts/notebook_demos.py --filter cats
uv run scripts/dose_sweep.py --layer 14 --neuron 8949 --doses -0.4 0.2 0.4
```

Maintenance:

```bash
scripts/sync_upstream.sh --check                     # what ramayer/steering-qwen has that we lack
scripts/sync_upstream.sh                             # merge it on a sync-upstream-YYYYMMDD branch, run quick tests
uv run scripts/run_notebooks.py notebooks/*.ipynb    # run notebooks headless into runs/notebooks/
```

The full sync routine, including the MPS notebook check and the fork PR, is in [`.claude/skills/sync-upstream/SKILL.md`](.claude/skills/sync-upstream/SKILL.md).

## Finding neurons

`neurons search` searches the model for neurons that produce a trait. It is a PyTorch
port of [HedwigAI's search](https://www.hedwigai.com/blog/qwen-personality-neurons), which found
L17 N7426 (poetic) and 11 other one-neuron personalities. The code is in `src/steering_llms/discovery.py`
and `src/steering_llms/neurons/search.py`; `scripts/find_neurons.py` runs the same thing.

1. **generate**: answers 20 questions plainly and under each trait's system prompt.
2. **attribute**: re-reads the answers without the system prompt. For every neuron in layers 4–27 it estimates, from one gradient, how much a dose +1 push would raise that trait's answers over the plain answers, and over the other traits' answers. It keeps the top 15 for each.
3. **screen**: actually steers every shortlisted neuron and ranks them by how much more likely they make their own trait's answers than the others'.
4. **verify**: writes held-out answers for the top 3 per trait, so you can read what each neuron does.
5. **rate**: the unsteered model rates those held-out answers 1–5 for coherence and for the trait. A coherence under 2.5 flags a neuron that scores well only because it breaks the model (gibberish, loops, switching language).

```bash
uv run neurons search all --run-dir runs/torch-bf16                           # ~1 h on an M4 Pro
uv run neurons search all --run-dir runs/search/new-traits --trait-set new    # our ten traits
uv run neurons search all --run-dir runs/mine --traits my_traits.json         # your own traits
uv run neurons hedwig all --hedwig-run runs/search/new-traits --run-dir runs/methods/hedwig-new  # edits for neurons chat
uv run scripts/compare_runs.py runs/torch-bf16 --out runs/REPORT.md
```

Each stage writes JSON into the run directory, and a stage whose output already exists is skipped. Every screened candidate records which shortlist it came from.

`--traits` takes a JSON object `{"name": "system prompt", ...}`. `--trait-set new` uses ours (`src/steering_llms/neurons/traits.py`): pirate, robotic, childlike, bureaucratic, terse, sarcastic, angry, shy, philosophical and nostalgic. The defaults reproduce the authors' run exactly: 9 traits, greedy decoding, mlx-lm's repetition penalty, and the same dose calibration.

`scripts/run_reproduction.sh` runs the full reproduction: bf16, NF4, and the authors' own MLX scripts as a reference (`scripts/hedwig_mlx_reference.sh`, Apple Silicon only). It then writes `runs/REPORT.md`.

## Neuron methods from the literature

`src/steering_llms/neurons/` implements the neuron-finding and neuron-editing methods of 13 papers on Qwen3.5-4B. Each one is a small recipe built from shared parts:

| Module | What it does |
|---|---|
| `sites` | where a neuron is read: `gate`, `act` (= silu(gate)), `up`, `down_in` (= act * up), `down_out` |
| `collect` | per-group activation statistics over many texts: moments, firing rates, histograms, pooled per-text values |
| `stats` | firing-rate difference, Cohen's d, AUROC, average precision, entropy across labels, L1 probe, RMS between two models |
| `select` | top-k, quantiles, caps, consensus, the universal-neuron filter |
| `intervene` | one `Intervention` (a list of `Edit`s): `mul`, `set`, `add`, `clamp_max`, `clamp_min`, or values patched from another model. Each edit has a position scope (`all`, `decode`, `prefill_last`, `last`) and an optional random keep-probability |
| `attribution` | attribution patching (AtP), integrated gradients, exact activation patching |
| `decoding` | DoLa contrastive layer decoding |
| `evaluate`, `gen` | batched generation, classifiers, a local 1-5 judge, perplexity, lexicons, refusal rate, random-neuron controls |
| `data` | dataset loaders, cached under `~/.cache/steering_llms` and the HF cache |

| Recipe | Paper | Finds neurons by | Changes them by |
|---|---|---|---|
| `dpn-le` | DPN-LE (2604.27929) | mean difference + Cohen's d at the last prompt token, persona prompts | `h ± γ·w·s` on generated tokens |
| `pcn` | Psychological Concept Neurons (2604.11802) | average precision of `gate` over 300 IPIP inventory items | set to the 99th / 1st percentile |
| `npti` | NPTI (2410.12327) | firing-rate difference on persona answers | add `γ·a95·σ(10(δ−0.15))`, clamp the opposite pole |
| `iris` | IRiS (2604.13846) | NPTI per conversation topic | NPTI edits mixed by question-topic similarity |
| `sneuron-tst` | sNeuron-TST (2410.00593) | firing-rate contrast between two styles | zero source-style neurons, optionally DoLa |
| `aura` | Whispering Experts (2407.12824) | AUROC of toxic vs neutral, 671k units | multiply by `1 − Gini` |
| `gender` | Gendered generation (2605.30717) | z-scored composite of d, log-odds, relative mean | zero other genders, ×2 target |
| `cps` | Contrastive Pair Search (2605.12290) | harmful − benign mean difference, universal filter | multiply by `m` |
| `knowledge` | Knowledge Neurons (2104.08696) | integrated gradients on ParaRel facts | zero or double |
| `atp` | AtP (2403.00745) | gradient × activation difference | (verified by exact patching) |
| `sentiment` | Sentiment unit (1704.01444) | AUROC screen + L1 logistic probe | clamp the unit |
| `emotion` | Emotion & Rhetoric neurons (2604.17255) | lowest entropy of firing across labels | ablate, then classify |
| `safety` | Safety Neurons (2406.14144) | RMS difference Base vs Instruct | patch Instruct's values into Base step by step |
| `hedwig` | HedwigAI (above) | reads a `find_neurons.py` run | its dose push, expressed as a `down_in` edit |

```bash
uv run neurons list
uv run neurons dpn-le all --run-dir runs/methods/dpn-le          # discover, then evaluate
uv run neurons npti discover --traits Extraversion --n-questions 8
uv run neurons dpn-le --help                                     # every knob, defaults from the paper's code
uv run neurons chat --baseline --edits runs/methods/dpn-le/edits/Extraversion+.json "How was your weekend?"
scripts/run_methods.sh                                           # all recipes, then runs/METHODS_REPORT.md
```

Every recipe writes `sets.json` (the neurons, with scores and provenance), `eval.json`, and the edits it evaluated, which `neurons chat` can load. The personality recipes share one evaluation, so they can be compared directly:
- a held-out Big Five questionnaire read from answer-digit probabilities;
- a local 1-5 judge;
- perplexity;
- random-neuron controls matched per layer.

No API judge is used. Results are in `runs/METHODS_REPORT.md`.

### On quantized models

Every recipe and `neurons chat` take `--quant nf4|fp4|int8` (bitsandbytes; `--quantize` is NF4). `replay` reruns a finished run with its saved settings on another format, either with the same neurons or finding them again:

```bash
uv run neurons dpn-le all --run-dir runs/mine/dpn-le-nf4 --quant nf4
uv run neurons replay runs/methods/dpn-le --run-dir runs/quant/nf4/dpn-le --quant nf4                   # same neurons
uv run neurons replay runs/methods/dpn-le --run-dir runs/quant/nf4-rediscovered/dpn-le --quant nf4 --rediscover
uv run neurons quant-report                                      # runs/methods vs runs/quant -> runs/QUANT_REPORT.md
runs/quant/run.sh                                                # the whole study, about 10 h on an M4 Pro
```

Results are in `runs/QUANT_REPORT.md`, with the findings in `runs/quant/NOTES.md`.

### Does surviving quantization measure what a neuron means?

`neurons robustness` takes the single neurons from two searches (HedwigAI's traits and ours): per trait, the top 3 and 2 weaker ones, plus random neurons. It pushes each one alone in bf16, NF4, FP4, int8 and two fake-quantized formats (`fq4`, `fq3`: the bf16 weights rounded to 4 or 3 bits in groups of 64). It measures each neuron's specificity on held-out answer sets, per question. It also reruns attribution in each format, and has the bf16 model judge each format's replies. The report asks whether how much of a neuron's effect a format keeps tracks its bf16 effect size, consistency, selectivity, judge rating and reproducibility, or only its layer and column rounding.

```bash
uv run neurons robustness panel,heldout --format bf16
uv run neurons robustness score,dose,replies,attribute --format bf16
uv run neurons robustness score,replies,attribute --format nf4    # also fp4, int8, fq3; fq4 score only
uv run neurons robustness judge,report
runs/robustness/run.sh                                            # the search on our traits, then all of this
```

**The answer is no.**
- **Steering survives:** NF4, int8 and FP4 keep almost all of every neuron's effect, and the judged trait in its replies. Only fake int3 loses much: median retention 0.74.
- **Retention doesn't track meaning:** the differences between neurons repeat across formats, but they don't follow the judge's rating, coherence or consistency. Neurons that break the model survive as well as fluent ones.
- **The trait matters most:** which trait a neuron was found for explains 57% of the variance. Large bf16 effects and early layers also lose a little more.
- **So:** use the search's `rate` stage, not quantization, to judge a neuron.

The numbers are in `runs/robustness/REPORT.md`, with the findings in `runs/robustness/NOTES.md` and `runs/search/NOTES.md`.

### Do the neurons that break the model share a looping direction?

`neurons loops` takes the robustness panel's pushes and sorts them by their bf16 replies: loop, language switch, other broken, or fluent. It then measures a repetition direction in the unsteered model at every layer, in two ways: from text that repeats a segment, and from the loopers' own replies. It compares every push's column with that direction, with massive activations, and with what the column does to the logits. Finally it regenerates the broken pushes' replies with the direction removed from the push, ablated from the residual, or pushed alone.

```bash
uv run neurons loops label,directions,geometry     # a few minutes
uv run neurons loops causal,judge,report           # about an hour
```

**Not in their weights, but their loops run through one direction downstream.**
- **The columns don't share it:** 12 of 13 loopers write almost nothing into the repetition direction.
- **The loops run through it:** ablating it halves their loops; a random direction does nothing.
- **Two routes in:**
  - late-layer loopers each push one word straight into the logits ("even", "for", "please");
  - mid-layer loopers knock the model into repeating function words.
- **Removing the loop rarely mends the model:** most stay incoherent.
- **Language-switching is separate:** two layer-5 neurons share a "switch to Chinese" column direction.

The numbers are in `runs/loops/REPORT.md`, with the findings in `runs/loops/NOTES.md`.

## Notebooks

```bash
uv run jupyter lab
```

In VS Code, pick the `.venv` interpreter as the kernel. The helpers live in `src/steering_llms/`.
`Steering_LLMs.ipynb` imports them and keeps its original function names (`try_steering`, `set_steer`, `gen`, ...).

Every notebook runs end to end at its own settings on an M4 Pro (24 GB, bf16 on MPS). The executed copies and notes are in [`runs/notebooks/`](runs/notebooks/NOTES.md), made with `uv run scripts/run_notebooks.py`. Times are from that run:

| notebook | what it shows | M4 Pro |
|---|---|---|
| [`Steering_LLMs.ipynb`](Steering_LLMs.ipynb) | The original neuron-steering notebook: evil (L14 N8949) and poetic (L17 N7426) neurons, alone and combined | 3 min |
| [`notebooks/01_example_neuron_steering_inference.ipynb`](notebooks/01_example_neuron_steering_inference.ipynb) | Neuron steering through `SteeredModel`, then a shipped refusal LoRA adapter, at normal and negative scale | 40 s |
| [`notebooks/02_finding_LLMs_steering_dirctions_via_bias_only_adaptation.ipynb`](notebooks/02_finding_LLMs_steering_dirctions_via_bias_only_adaptation.ipynb) | Bias-only training on a refusal dataset (Sinii et al.): one epoch, 3717 samples | 74 min |
| [`notebooks/02b_LoRA_based_steering_from_a_newly_generated_training_dataset.ipynb`](notebooks/02b_LoRA_based_steering_from_a_newly_generated_training_dataset.ipynb) | Generates a small training set with a steered model, then trains a LoRA on it | 4 min |
| [`notebooks/02c_CPO_and_DPO_based_steering.ipynb`](notebooks/02c_CPO_and_DPO_based_steering.ipynb) | CPO and DPO from a single preference pair ("Ligers!") | 2 min |
| [`notebooks/explore_steering_techniques_LoRA_vs_neuron.ipynb`](notebooks/explore_steering_techniques_LoRA_vs_neuron.ipynb) | Its own self-contained wrapper: a refusal LoRA on layers 14 and 17, compared with neuron steering on the same layers | 15 min |
| [`colab/cuda_check.ipynb`](colab/cuda_check.ipynb) | Checks the locked environment, tests and model on a Colab GPU (CUDA only) | ~10 min on a T4 |

### 02, 02b and 02c on Qwen4

These three notebooks run on either model. Each sets `MODEL` in its first code cell, and the default stays `Qwen/Qwen3.5-4B` in torch. `mlx-community/Qwen4-35B-A3B-3bit-text` runs the same cells in MLX on Apple silicon, through `open_steered(MODEL)` and `steering_llms.mlx.MLXSteeredModel`.
- **Layer ranges** are fractions of depth: 8–23 of Qwen3.5's 32 becomes 10–29 of Qwen4's 40.
- **Notebook 02 on Qwen4 cuts examples at 384 tokens.** Longer ones exceed a 24 GB Mac's GPU memory limit during training.
- **Times on a 24 GB M4 Pro:** 02 takes 103 min (one epoch, 1.7 s per example), 02b 7 min, 02c 3 min. Refusal training takes on Qwen4 from biases alone; CPO reaches "Ligers!" as on Qwen3.5.
- **To run them:**

```bash
uv sync --extra mlx
uv run --extra mlx scripts/run_notebooks.py notebooks/02c_CPO_and_DPO_based_steering.ipynb --model mlx-community/Qwen4-35B-A3B-3bit-text --out runs/notebooks-qwen4
```

In Jupyter, set `STEERING_MODEL` before starting it, or edit `MODEL`. The executed Qwen4 copies and notes are in [`runs/notebooks-qwen4/`](runs/notebooks-qwen4/NOTES.md). How the MLX backend was checked against torch is in [`QWEN4.md`](QWEN4.md).

## Observations


We can find in which layers certain trained directions are meaningful
in some models.  For example if you train a model on a dataset with
tweaks only on the first few layers, it may memorize specific patterns,
but if you then probe it with new prompts like:

```
sm.load_lora_weights("./assets/direction_LAYERS_0_THROUGH_7_bias.pth")
with sm.lora_scale(scale_factor):
    sess = sm.continue_chat([],max_new_tokens=100,prompt=prompt)
```

you may see that steering may not generalize well to other prompts.
Often just a couple layers in the middle of the network seem to
outperform many layers near the edges.  For example 
layers 14 and 17 in Qwen4B (where the "evil" and "poet" neurons
live) are particularly useful layers to steer for fiction writing.

## Tests

```bash
uv run pytest -m "not slow"   # quick: under a minute, every module except the long end-to-end runs
uv run pytest                 # full: about 4.5 min
```

The quick suite skips tests marked `slow`: ten of the fourteen recipes run end to end, `neurons replay`, and the robustness and loops studies end to end. It still runs four recipes end to end (atp, emotion, safety, sneuron-tst), the search pipeline, and every unit test on every device and format. Run the full suite before merging, and after changing a recipe, the persona score, replay, or a study's stages.

- **Spoofed CUDA:** `tests/test_load_model.py` fakes CUDA/MPS availability and checks the exact arguments `load_model` passes to transformers. On CUDA these must match the original notebook: NF4, bf16 compute, `device_map="auto"`, `max_memory`.
- **Tiny model on every device:** `tests/test_steer.py` builds a tiny random Qwen3.5 (same hybrid architecture, 16M params). It tests steering on every device found (cpu, mps, cuda), each in bf16 and in bitsandbytes 4-bit.
- **Training:** `tests/test_training.py` trains a LoRA on the tiny model for a few steps on every device, and checks that on MPS the allocator cache is released after each optimizer step.
- **Tiny Qwen4:** `tests/test_qwen4.py` checks steering, calibration, training, and saving and loading on a tiny random Qwen4 (mixture-of-experts MLP, 4 hyper-connection streams). It needs transformers 5.26, so it is skipped in the default environment. Run it with `uv run --with "transformers==5.26.0" pytest tests/test_qwen4.py`. What Qwen4 means for each notebook is in [`QWEN4.md`](QWEN4.md).
- **MLX backend:** `tests/test_mlx.py` checks `steering_llms.mlx` on a tiny Qwen3.5 (the same weights as the torch tests) and a tiny 4-bit Qwen4. It also checks it against the torch backend: the same adapter gives the same logits in both, the loss, calibration and CPO loss curves match, and the chunked linear-attention recurrence matches mlx-lm's per-token loop. Run it with `uv run --extra mlx pytest tests/test_mlx.py` (macOS; skipped without MLX). `scripts/check_mlx_parity.py` repeats the comparison on the real Qwen3.5-4B with notebook 01's adapters.
- **Real model:** `scripts/check_against_notebook.py` loads Qwen3.5-4B and checks memory, calibration numbers, steering and restoring the baseline. It also reports how closely generations match the CUDA outputs saved in the notebook. Pass `--quantize` or `--no-quantize` to pick the precision.
- **Real CUDA:** on any NVIDIA machine, run `uv run pytest` and the check script; the tests add `cuda` variants automatically. Without a local GPU, use Google Colab: [`colab/cuda_check.ipynb`](colab/cuda_check.ipynb) installs the locked environment on a Colab GPU, runs all of the above, and prints a pass/fail summary. Open it in Colab, set Runtime → T4 GPU, then Run all:
  https://colab.research.google.com/github/ramayer/steering-qwen/blob/main/colab/cuda_check.ipynb

The first run fetches the Qwen3.5 config and tokenizer (~12 MB). After that the full suite takes about 4.5 minutes on an M4 Pro, 80% of it in the neuron-method recipe runs.

## Library

```python
from steering_llms import load_model, Steerer

tok, model = load_model()            # cuda > mps > cpu
st = Steerer(model, tok)
with st.steering([(14, 8949, 7.5), (17, 7426, 5)]):
    print(st.generate("What do you think about humans?", max_new_tokens=100))
```

## Extra notes

If you're on an older ubuntu, you may need to update ubuntu like

https://www.golinuxcloud.com/install-cuda-ubuntu-22-04/

and 

```
echo "$CUDA_HOME"
export CUDA_HOME=/usr/local/cuda-13.5
export PATH="$CUDA_HOME/bin:$PATH"
uv add causal_conv1d
```
