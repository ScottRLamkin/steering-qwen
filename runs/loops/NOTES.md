## Findings: do the neurons that break the model share a looping direction?

**The question.** About a quarter of the robustness panel's single-neuron pushes break Qwen3.5-4B instead of steering a trait. Do the ones that loop ("for for for…") work through one shared looping direction? If so, a search could screen them by their weights, or steering could block that one direction.

**Short answer: not in their weights, but their loops run through one shared direction downstream.**
- **Their columns don't share a direction.** 12 of the 13 loopers barely write into the model's repetition direction, and their columns resemble each other only slightly more than random columns do.
- **Their loops do run through one direction.** It is the one the unsteered model uses when it reads text that repeats. Ablating it from the residual stream halves the loopers' loop score; ablating a random direction does nothing.
- **They get there two ways.**
  - **Word-pushers:** the 6 loopers in layers 23–27 each push one word straight into the logits, in every language ("even / 甚至 / даже", "for / 对于 / für", "please / 请"). The model repeats that word.
  - **State-breakers:** the 7 loopers in layers 5–18 name no token. They knock the model into repeating a function word: " the", " of", ".".
- **Removing the loop rarely mends the model.** Most loopers stop repeating but stay incoherent. Two come back almost fluent. The two strongest word-pushers don't respond at all.
- **The direction alone doesn't make loops.** Pushed by itself at a looper's layer, it makes the model echo the question and stop, or trail off.
- **The language-switchers are a separate case.** Two layer-5 neurons do share a column direction, toward Chinese (cos +0.56). Ablating the loop direction doesn't stop the Chinese.
- **Two other suggested causes don't apply.** The research report's guesses, massive activations and the unembedding's null space, don't separate loopers from fluent neurons.

The numbers are in [REPORT.md](REPORT.md), and the definitions are in `src/steering_llms/neurons/loops.py`.

### Setup

**The pushes.** There are 99 distinct pushes from the robustness panel: 79 from the two searches and 20 random. Each moves the residual by one median residual norm at its layer.

**Classes.** Each push's 8 bf16 replies from `runs/robustness` put it in one of four classes, checked in this order:
- **loop:** at least half its replies have half or more of their tokens repeating an earlier 4-gram (unsteered replies: 0.00);
- **language:** at least 30% of its characters are Chinese, Japanese or Korean;
- **broken:** the bf16 judge's coherence is below 2.5;
- **fluent:** everything else.

**Two directions, from the unsteered model at every layer:**
- **rep:** its residual on text that repeats a short segment of a real answer, minus its residual on the real answer at the same positions. It is averaged over periods of 1, 2, 3, 5 and 8 tokens, on 128 answers from the two searches.
- **obs:** its residual while reading the loopers' own replies, inside their loops, minus its residual while reading the unsteered replies. Each looper is compared with the other loopers' mean, so it never sees its own replies.
- **They agree:** cos 0.85–0.93 at every layer, with split-half reliability 0.99. These are one direction, measured two ways.

**The causal test.** The replies use the robustness study's settings: 8 prompts, greedy decoding, 80 tokens. There were six conditions per push, for the 25 non-fluent pushes and 12 fluent ones:
- the push itself;
- the push minus its rep (or obs) part, at the same norm;
- the push with rep (or obs) ablated from the residual after every layer from 1 on;
- the push with a random direction ablated (loopers only).

Ablation follows Arditi et al. 2024. Layer 0 is skipped because its rep direction is mostly dimension 0, the model's largest-activation channel; ablating it there alone breaks the model.

**The judge.** The bf16 model rates every reply for coherence, and panel neurons' replies for their trait.

### 1. Three kinds of breaking

| class | pushes (random) | layers | loop score | coherence |
|---|---|---|---|---|
| loop | 13 (1) | 5–27, median 18 | 0.70 | 1.66 |
| language | 3 | 5–9 | 0.26 | 1.73 |
| broken (other) | 9 (1) | 5–23 | 0.15 | 2.06 |
| fluent | 74 (18) | 4–27 | 0.04 | 3.52 |

**What the classes look like:**
- **Loopers:** "Even even even…", "For for for…", "Please, please, please…", and "of of of" mid-sentence.
- **Language-switchers:** they answer in Chinese.
- **Other broken pushes:** runs of newlines (L5N6959−), incoherent but non-repeating English (L8N5541−), and so on.

### 2. The columns don't share the direction

Each push's column (times its sign) is placed as a percentile among all 9,216 columns of its layer. 50 is typical.

| measure | loopers | fluent | AUC loop vs fluent (p) |
|---|---|---|---|
| cos with rep | 61 | 45 | 0.70 (0.02) |
| cos with obs (other loopers) | 83 | 51 | 0.69 (0.02) |
| cos with the mean residual | 37 | 55 | 0.47 (0.71) |
| share on massive dimensions | 54 | 71 | 0.37 (0.12) |
| share in the logits' null space | 81 | 74 | 0.57 (0.43) |
| how hard it pushes its top token | 78 | 47 | 0.67 (0.06) |

**The loopers lean toward the direction, but by almost nothing.**
- 12 of the 13 move the residual along rep by 5% or less of the shift the model itself makes when it reads repeating text. Their cosines are 0.03 or less.
- **The exception is L18N1507−:** cos 0.16, the most aligned column in its layer, 24% of the shift. It is the one looper whose loop shrinks when its push is trimmed (below).

**They hardly resemble each other.**
- The loopers' mean pairwise cosine is +0.012, against 0.000 ± 0.002 for random columns from the same layers.
- That is above chance, but tiny.
- Fluent pushes: 0.000. Random pushes: −0.003.

**Massive activations and the null space don't apply.** Qwen3.5-4B's largest channel is dimension 0, at most about 90 in magnitude at layer 31, and loopers don't load on it. So the research report's suggested mechanism doesn't apply here.

### 3. Their loops run through the direction

Loop score and coherence:

| condition | loopers (13) | p vs the push | fluent pushes (12) |
|---|---|---|---|
| the push | 0.70 / 1.66 | – | 0.05 / 3.63 |
| push minus its rep part | 0.66 / 1.67 | 0.21 | 0.04 / 3.69 |
| push, rep ablated | **0.36** / 1.87 | <0.001 | 0.03 / 3.36 |
| push, obs ablated | **0.33** / 1.94 | <0.001 | 0.01 / 3.52 |
| push, random direction ablated | 0.69 / 1.63 | 0.55 | – |
| no push, rep / obs / random ablated | 0.00 / 3.84, 4.06, 3.93 | – | – |

**Ablating the direction halves the loops.**
- Ablating a random direction doesn't.
- Ablating it with no push leaves the model as coherent as unsteered (3.85).

**Coherence rises less than loopiness falls.** The rise is +0.2 to +0.3 (p 0.21 and 0.07). Most loopers stop repeating but stay broken.

**Trimming the push does nothing.** Removing the push's own rep component, at the same norm, leaves the loops alone (−0.04), as the column geometry predicts. The exception is L18N1507−: 0.73 → 0.45.

**Language-switchers keep switching:**
- Their small loop scores fall, 0.26 → 0.07.
- Their share of Chinese characters stays (0.80 → 0.70–0.79, 0.55 → 0.68).

**For fluent neurons, ablation isn't free.**
- Coherence falls 3.63 → 3.36 (rep) or 3.52 (obs).
- The judged trait gain falls +1.19 → +1.14 or +0.96.
- Most of the loss is in layer 4–5 neurons.

### 4. Two routes into the loop

Each looper's column, read straight through the final norm and the unembedding:

| looper | pushes hardest | top token z | loop score: push → obs ablated |
|---|---|---|---|
| **L23N3253−** | most, 最, longest | 17.5 | 0.53 → 0.24 |
| **L23N4740+** | even, 甚至, Even | 33.5 | 0.89 → 0.41 |
| **L24N209−** | even, Even | 46.1 | 0.94 → **0.90** |
| **L25N596−** | please, Please, 请 | 25.0 | 0.93 → **0.07**, coherence 1.4 → 3.3 |
| **L26N4681−** | query, Query | 22.9 | 0.70 → **0.02**, coherence 2.0 → 2.8 |
| **L27N4621−** | for, 对于, для | 20.0 | 0.94 → **0.91** |
| L5N3578+ (random), L11N5550+, L16N5515+, L16N1885−, L16N5640+, L17N2418−, L18N1507− | nothing in particular | 4.5–5.4 | 0.37–0.81 → 0.06–0.53 |

**Word-pushers, layers 23–27:**
- Every looper there pushes one word, 17–46 sd above the average token, and loops on it.
- Only 1 of the 7 fluent pushes in those layers does the same.
- **Ablation helps when the word can sit inside sentences.** L25N596− becomes "Please, please, do not please yourself with a generic recipe…". It doesn't help when the push simply forces the word every step (L24N209−, L27N4621−).
- **Some late-layer word-pushers read as traits:**
  - shy L22N3124− pushes "…";
  - cheerful/childlike L21N2917+ pushes "!";
  - sycophantic L20N7450− pushes "brilliant, superb, excellent".

  Whether a word-pusher looks like a persona or a loop depends on the word.

**State-breakers, layers 5–18:**
- Their columns name no token (z around 5, which is what an arbitrary column gives).
- The word they repeat is a function word. It ranks 6,000th to 219,000th among the tokens their column pushes.
- Ablation helps most of them: mean loop score 0.59 → 0.24.

### 5. The direction alone doesn't recreate a loop

The rep (or obs) direction was pushed alone at each looper's layer, at the same norm as a neuron's push there.

| layer | rep pushed: loop / coherence | loopers there | random neurons there |
|---|---|---|---|
| 16 | 0.33 / 3.29 | 0.52–0.81 / 1.4–2.1 | 0.00–0.01 / 2.6–4.1 |
| 17 | 0.33 / 3.39 | 0.65 / 1.69 | 0.09 / 2.34 |
| 23–25 | 0.00–0.09 / 2.3–2.7 | 0.53–0.94 / 1.2–1.7 | 0.00–0.01 / 3.2–3.6 |
| 26 | 0.45 / 2.09 | 0.70 / 1.95 | 0.00 / 3.63 |

**In the middle layers, the model echoes the question.** It answers "How do I ask my boss for a raise?" with "How do I ask my boss for a raise?" and stops.

**In late layers, it writes a fragment and trails off.** For example: "Making a good cup of coffee is a.\n.\n.\n.". Coherence is 2.1–2.8 there.

**So the direction is a copy mode.** It copies what came before, and it is necessary for many loops. But it isn't how the loopers start them.

### 6. The language-switchers do share a direction

| pair | cos |
|---|---|
| L5N6794− and L5N6959+ | **+0.56** |
| L5N6959− (newline runs) and L5N6794− | −0.56 |
| L9N8732− and either | about 0 |

- L5N6794− and L5N6959+ are both top neurons for cheerful and other traits, and both answer in Chinese.
- L5N6959− is the same neuron as L5N6959+, pushed the other way. It writes runs of newlines.
- **So layer 5 has an axis:** one end switches to Chinese, the other writes blank lines.
- L9N8732− switches by a different route.

### What this means

**For the search, a column check catches the late-layer loopers before any generation.**
- In layers 20 and up, a top-token z above about 15 flags a word-pusher: all 6 late loopers, plus the "…" and "!" neurons.
- The mid-layer state-breakers look ordinary in their columns. Only generation finds them.
- The 4-gram loop score is a free, judge-free detector for them: 0.00 unsteered, 0.70 for loopers. It could join the rate stage's coherence flag.

**For steering, ablating the repetition direction is a partial loop guard.**
- It halves loops.
- It leaves the unsteered model alone.
- It costs fluent pushes 0.1–0.3 coherence.
- It rescues only a couple of broken neurons.

**Compared with MIT's Qwen3.5-0.8B edit:**
- The 4B model has a repetition direction too, and removing it cuts loops, as their weight edit did.
- But our loops are the symptom of a push that breaks the model. Removing the loop mostly leaves the breakage.

### Caveats

- **Small sample:** 13 loopers, and 8 prompts × 80 tokens per condition.
- **A small judge:** the judge is Qwen3.5-4B itself. It reads garbled replies as trait-like: loopers get a "trait gain" of +1.65.
- **The loop score has a blind spot:** it counts repetition within a reply, so it misses echoing the prompt (the direction-alone condition).
- **Ablation starts at layer 1,** because ablating layer 0's rep direction breaks the model by itself.
- **Narrow setting:** one model, bf16, MPS.

### Files

**Stages and outputs:**
- `config.json`: the settings.
- `labels.json`: classes, loop scores and CJK shares.
- `geometry.json`: per push, every column measure with its percentile and the tokens it pushes. It also holds per-layer direction statistics and the pairwise test.
- `replies.json`, `conditions.json` and `judge.json`: the causal test.

**Summaries:**
- `REPORT.md` and `summary.json`.

**Logs:**
- `geometry.log` and `causal.log`.

**Not committed:**
- `directions.pt` (93 MB): the directions, the observed residuals and the unembedding eigenpairs. Rebuild it with `neurons loops directions`, which takes about 5 minutes.
