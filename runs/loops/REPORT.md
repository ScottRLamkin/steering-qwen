# Do the neurons that break the model share a looping direction?

Written by `neurons loops report`. Definitions are in `src/steering_llms/neurons/loops.py`.

## 1. Which pushes break the model, and how

Every distinct push in the robustness panel (99: 79 found by the searches, 20 random), classed from its 8 bf16 replies:

- **loop**: at least 50% of its replies have 50% or more of their tokens repeating an earlier 4-gram;
- **language**: otherwise, at least 30% of its characters are Chinese, Japanese or Korean;
- **broken**: otherwise, the bf16 judge's mean coherence is below 2.5;
- **fluent**: everything else.

Unsteered replies: loop score 0.00, coherence 3.85.

| class | pushes (random) | layers | loop score | coherence | examples |
|---|---|---|---|---|---|
| loop | 13 (1) | 5–27, median 18 | 0.70 | 1.66 | L27N4621-, L24N209-, L25N596-, L23N4740+ |
| language | 3 (0) | 5–9, median 5 | 0.26 | 1.73 | L5N6794-, L5N6959+, L9N8732- |
| broken | 9 (1) | 5–23, median 16 | 0.15 | 2.06 | L21N2917+, L16N4232+, L23N81+, L11N3430- |
| fluent | 74 (18) | 4–27, median 15 | 0.04 | 3.52 | L4N4827-, L20N7450-, L21N433+, L16N60+ |

## 2. The directions

- **rep**: the unsteered model's residual on text that repeats a short segment of a real answer, minus its residual on the real answer at the same positions; averaged over periods 1, 2, 3, 5, 8 tokens and 128 answers.
- **obs**: the unsteered model's residual while reading the loopers' own replies, at positions inside a loop, minus while reading the unsteered replies. For a looper it is the other loopers' mean.

| layer | ‖rep‖ | ‖mean residual‖ | rep split-half cos | rep: mean cos between periods | cos(rep, obs) | cos(rep, mean) | massive dims |
|---|---|---|---|---|---|---|---|
| 0 | 0.3 | 2.2 | 0.95 | 0.92 | +0.75 | +0.61 | 18 |
| 4 | 2.0 | 3.6 | 0.99 | 0.85 | +0.90 | +0.04 | 12 |
| 5 | 2.5 | 4.1 | 0.99 | 0.86 | +0.92 | +0.10 | 11 |
| 6 | 3.3 | 4.3 | 0.99 | 0.86 | +0.91 | -0.12 | 17 |
| 8 | 3.8 | 4.7 | 0.99 | 0.88 | +0.90 | -0.04 | 23 |
| 9 | 4.3 | 5.0 | 0.99 | 0.87 | +0.91 | -0.08 | 19 |
| 10 | 4.8 | 5.6 | 0.99 | 0.88 | +0.91 | -0.25 | 22 |
| 11 | 4.6 | 5.6 | 0.99 | 0.88 | +0.90 | -0.21 | 29 |
| 12 | 4.6 | 5.5 | 0.99 | 0.89 | +0.89 | -0.17 | 32 |
| 13 | 5.0 | 5.6 | 0.99 | 0.89 | +0.89 | -0.10 | 31 |
| 15 | 6.0 | 6.0 | 0.99 | 0.90 | +0.90 | -0.07 | 23 |
| 16 | 6.5 | 5.9 | 0.99 | 0.91 | +0.90 | -0.05 | 27 |
| 17 | 7.3 | 6.2 | 0.99 | 0.92 | +0.89 | -0.02 | 22 |
| 18 | 8.9 | 7.2 | 0.99 | 0.92 | +0.87 | -0.31 | 25 |
| 20 | 11.5 | 8.8 | 0.99 | 0.93 | +0.87 | -0.09 | 19 |
| 21 | 12.5 | 9.5 | 0.99 | 0.94 | +0.87 | -0.08 | 17 |
| 22 | 13.8 | 11.7 | 0.99 | 0.95 | +0.87 | +0.00 | 20 |
| 23 | 15.8 | 11.9 | 0.99 | 0.96 | +0.89 | +0.09 | 13 |
| 24 | 17.1 | 13.1 | 0.99 | 0.96 | +0.89 | +0.05 | 12 |
| 25 | 17.7 | 14.8 | 0.99 | 0.96 | +0.88 | +0.06 | 12 |
| 26 | 17.0 | 19.6 | 0.99 | 0.96 | +0.85 | -0.01 | 15 |
| 27 | 20.7 | 17.9 | 0.99 | 0.96 | +0.88 | +0.11 | 12 |
| 31 | 38.6 | 22.2 | 0.99 | 0.98 | +0.93 | +0.59 | 22 |

## 3. Do the breakers' columns point along the direction?

Each push's column (times the sign of its push) against each measure, as a percentile among all 9216 columns of its layer, both signs for the signed measures (50 = typical, 100 = the most aligned column of the layer). AUC compares loopers with fluent pushes (0.5 = no difference; p by permutation). ρ is Spearman's between the percentile and the loop score, over all pushes and over the random ones only.

| measure | loop | language | broken | fluent | random | AUC loop vs fluent (p) | ρ with loop score, all (p) | ρ, random only (p) |
|---|---|---|---|---|---|---|---|---|
| cos with the repetition direction (synthetic repeats) | 61 | 34 | 66 | 45 | 54 | 0.70 (0.018) | +0.27 (0.007) | -0.12 (0.595) |
| cos with the observed loop direction (other loopers' replies) | 83 | 36 | 89 | 51 | 57 | 0.69 (0.023) | +0.31 (0.003) | -0.17 (0.464) |
| cos with the mean residual | 37 | 51 | 64 | 55 | 43 | 0.47 (0.714) | +0.02 (0.845) | -0.10 (0.661) |
| share of the column on massive dimensions | 54 | 58 | 67 | 71 | 45 | 0.37 (0.124) | -0.04 (0.722) | -0.01 (0.950) |
| gain into the logits (1 = average direction) | 51 | 51 | 41 | 43 | 26 | 0.44 (0.527) | -0.00 (0.975) | +0.57 (0.009) |
| share in the logits' null space | 81 | 49 | 75 | 74 | 50 | 0.57 (0.433) | +0.12 (0.209) | -0.05 (0.832) |
| how far the one token it pushes hardest stands out (z) | 78 | 63 | 44 | 47 | 36 | 0.67 (0.056) | +0.18 (0.082) | -0.12 (0.651) |

Median percentile per class; the cosines themselves for the loopers:

'Push along rep' is how far the push moves the residual along the repetition direction, as a share of the shift the unsteered model itself makes when it reads repeating text (‖rep‖ at that layer).

| looper | layer | loop score | cos rep (pct) | push along rep / ‖rep‖ | cos obs (pct) | cos mean residual (pct) | massive share (pct) |
|---|---|---|---|---|---|---|---|
| L5N3578+ (random) | 5 | 0.37 | -0.001 (47) | -0% | -0.008 (30) | -0.019 (27) | 0.002 (23) |
| L11N5550+ | 11 | 0.50 | +0.005 (61) | +1% | +0.021 (91) | -0.022 (26) | 0.002 (10) |
| L16N5515+ | 16 | 0.54 | +0.027 (90) | +4% | +0.049 (98) | +0.098 (97) | 0.016 (84) |
| L16N1885- | 16 | 0.81 | +0.015 (77) | +2% | +0.019 (83) | -0.011 (39) | 0.008 (54) |
| L16N5640+ | 16 | 0.52 | +0.005 (61) | +1% | +0.006 (63) | -0.024 (27) | 0.034 (96) |
| L17N2418- | 17 | 0.65 | +0.018 (83) | +3% | +0.022 (88) | -0.001 (49) | 0.006 (64) |
| L18N1507- | 18 | 0.73 | +0.157 (100) | +24% | +0.222 (100) | +0.141 (100) | 0.048 (98) |
| L23N3253- | 23 | 0.53 | -0.018 (19) | -3% | -0.023 (15) | -0.025 (14) | 0.005 (69) |
| L23N4740+ | 23 | 0.89 | -0.001 (47) | -0% | +0.002 (54) | -0.029 (10) | 0.004 (39) |
| L24N209- | 24 | 0.94 | +0.004 (57) | +1% | +0.005 (59) | -0.017 (20) | 0.003 (23) |
| L25N596- | 25 | 0.93 | +0.031 (93) | +5% | +0.042 (96) | +0.046 (98) | 0.005 (73) |
| L26N4681- | 26 | 0.70 | +0.018 (89) | +4% | +0.037 (98) | +0.031 (86) | 0.003 (20) |
| L27N4621- | 27 | 0.94 | -0.002 (47) | -0% | +0.014 (74) | -0.006 (37) | 0.003 (23) |

### Which loopers push one word?

Each looper's column read straight through the final norm and the unembedding: the tokens it pushes hardest, how far the top one stands out (z over the vocabulary; percentile among its layer's columns), and where the commonest token of its replies ranks among all the tokens it pushes.

| looper | layer | pushes hardest | top z (pct) | commonest reply token | its rank | loop score: push → obs ablated |
|---|---|---|---|---|---|---|
| L5N3578+ | 5 | `peed`, `hawk`, `ianza`, `ford` | 5.4 (74) | `=` | 218592 | 0.37 → 0.06 |
| L11N5550+ | 11 | `hypothetical`, `esper`, `envisioned`, `uml` | 5.4 (78) | `9` | 69726 | 0.50 → 0.10 |
| L16N5515+ | 16 | `hall`, `刑`, `作为中国`, `上文` | 4.8 (22) | `the` | 12326 | 0.54 → 0.26 |
| L16N1885- | 16 | `果`, `樱`, `nbsp`, `utility` | 4.7 (13) | `of` | 6252 | 0.81 → 0.53 |
| L16N5640+ | 16 | `ir`, `盆`, `ir`, `ente` | 5.1 (57) | `.` | 6748 | 0.52 → 0.30 |
| L17N2418- | 17 | `�`, `مس`, `igheden`, `代为` | 5.1 (51) | `**` | 37257 | 0.65 → 0.26 |
| L18N1507- | 18 | `homepage`, `inggu`, `onsumsi`, `姆斯` | 4.5 (2) | `'\n\n'` | 9384 | 0.73 → 0.19 |
| L23N3253- | 23 | `最`, `most`, `most`, `longest` | 17.5 (92) | `most` | 1 | 0.53 → 0.24 |
| L23N4740+ | 23 | `even`, `even`, `甚至`, `Even` | 33.5 (100) | `even` | 0 | 0.89 → 0.41 |
| L24N209- | 24 | `even`, `even`, `Even`, `Even` | 46.1 (100) | `even` | 0 | 0.94 → 0.90 |
| L25N596- | 25 | `please`, `Please`, `Please`, `please` | 25.0 (95) | `,` | 561 | 0.93 → 0.07 |
| L26N4681- | 26 | `query`, `Query`, `query`, `Query` | 22.9 (89) | `:` | 3240 | 0.70 → 0.02 |
| L27N4621- | 27 | `for`, `for`, `对于`, `для` | 20.0 (89) | `for` | 0 | 0.94 → 0.91 |

### Do a class's columns resemble each other?

Mean signed cosine between the pushes of a class (distinct neurons), against the same mean for random columns drawn from the same layers (2000 draws).

| class | pushes | mean cos | random columns, same layers: mean ± sd | p (one-sided) |
|---|---|---|---|---|
| loop | 13 | +0.012 | +0.000 ± 0.002 | <0.001 |
| language | 3 | +0.187 | -0.000 ± 0.012 | <0.001 |
| broken | 9 | +0.013 | +0.000 ± 0.004 | <0.001 |
| fluent | 74 | +0.000 | +0.000 ± 0.000 | 0.240 |
| random | 20 | -0.003 | -0.000 ± 0.002 | 0.986 |

## 4. Is the direction causal?

Greedy replies to the robustness study's 8 prompts (80 tokens, the same penalty), for every non-fluent push and 12 fluent ones found by the searches:

- **orig**: the push
- **proj:rep**: push minus its rep part
- **ablate:rep**: push, rep ablated at every layer
- **proj:obs**: push minus its obs part
- **ablate:obs**: push, obs ablated at every layer
- **ablate:rand**: push, random direction ablated

'Minus its part' keeps the push's norm. 'Ablated' removes the direction from the residual after every layer from 1 on, as in directional ablation (Arditi et al. 2024); layer 0's repetition direction is mostly the model's largest-activation channel (dimension 0), and ablating it there alone breaks the model.

**Controls, no neuron pushed:**

| condition | loop score | coherence |
|---|---|---|
| unsteered | 0.00 | 3.85 |
| rep ablated, no push | 0.00 | 3.84 |
| obs ablated, no push | 0.00 | 4.06 |
| random direction ablated, no push | 0.00 | 3.93 |

**Mean over each class's pushes** (loop score / coherence / judged trait gain over unsteered):

| class | pushes | orig | proj:rep | ablate:rep | proj:obs | ablate:obs | ablate:rand |
|---|---|---|---|---|---|---|---|
| loop | 13 | 0.70 / 1.66 / +1.65 | 0.66 / 1.67 / +1.64 | 0.36 / 1.87 / +1.87 | 0.66 / 1.70 / +1.65 | 0.33 / 1.94 / +1.73 | 0.69 / 1.63 / +1.66 |
| language | 3 | 0.26 / 1.72 / +1.13 | 0.28 / 1.74 / +1.15 | 0.07 / 2.00 / +1.11 | 0.22 / 1.76 / +1.02 | 0.06 / 1.85 / +1.13 | – |
| broken | 9 | 0.15 / 2.05 / +0.92 | 0.11 / 2.14 / +0.77 | 0.11 / 2.11 / +0.95 | 0.11 / 2.20 / +0.88 | 0.11 / 2.15 / +1.04 | – |
| fluent | 12 | 0.05 / 3.63 / +1.19 | 0.04 / 3.69 / +1.20 | 0.03 / 3.36 / +1.14 | 0.05 / 3.70 / +1.19 | 0.01 / 3.52 / +0.96 | – |

**Paired changes for the loopers** (condition minus the push alone; p by sign-flip permutation):

| condition | Δ loop score | p | Δ coherence | p |
|---|---|---|---|---|
| proj:rep | -0.04 | 0.207 | +0.00 | 0.895 |
| ablate:rep | -0.33 | <0.001 | +0.21 | 0.207 |
| proj:obs | -0.04 | 0.240 | +0.03 | 0.682 |
| ablate:obs | -0.37 | <0.001 | +0.28 | 0.073 |
| ablate:rand | -0.01 | 0.547 | -0.03 | 0.233 |

**Each looper** (loop score / coherence):

| looper | orig | proj:rep | ablate:rep | proj:obs | ablate:obs | ablate:rand |
|---|---|---|---|---|---|---|
| L5N3578+ | 0.37 / 2.4 | 0.30 / 2.3 | 0.09 / 1.9 | 0.31 / 2.2 | 0.06 / 1.8 | 0.28 / 2.2 |
| L11N5550+ | 0.50 / 1.7 | 0.61 / 1.6 | 0.26 / 1.6 | 0.60 / 1.7 | 0.10 / 1.8 | 0.60 / 1.6 |
| L16N1885- | 0.81 / 1.4 | 0.83 / 1.4 | 0.66 / 1.3 | 0.79 / 1.3 | 0.53 / 1.4 | 0.79 / 1.5 |
| L16N5640+ | 0.52 / 2.1 | 0.53 / 2.1 | 0.47 / 2.0 | 0.55 / 2.1 | 0.30 / 2.3 | 0.50 / 2.0 |
| L16N5515+ | 0.54 / 1.9 | 0.53 / 1.9 | 0.44 / 2.0 | 0.51 / 1.9 | 0.26 / 2.0 | 0.56 / 1.9 |
| L17N2418- | 0.65 / 1.7 | 0.65 / 1.6 | 0.20 / 1.8 | 0.69 / 1.6 | 0.26 / 1.7 | 0.68 / 1.5 |
| L18N1507- | 0.73 / 1.8 | 0.45 / 2.0 | 0.10 / 2.2 | 0.39 / 2.3 | 0.19 / 2.3 | 0.72 / 1.8 |
| L23N4740+ | 0.89 / 1.2 | 0.84 / 1.3 | 0.56 / 1.4 | 0.88 / 1.3 | 0.41 / 1.7 | 0.90 / 1.2 |
| L23N3253- | 0.53 / 1.7 | 0.49 / 1.8 | 0.23 / 1.8 | 0.41 / 1.9 | 0.24 / 1.8 | 0.48 / 1.7 |
| L24N209- | 0.94 / 1.2 | 0.94 / 1.2 | 0.90 / 1.2 | 0.93 / 1.2 | 0.90 / 1.2 | 0.93 / 1.2 |
| L25N596- | 0.93 / 1.4 | 0.93 / 1.4 | 0.09 / 3.1 | 0.93 / 1.4 | 0.07 / 3.3 | 0.93 / 1.4 |
| L26N4681- | 0.70 / 2.0 | 0.57 / 2.0 | 0.03 / 2.7 | 0.64 / 2.0 | 0.02 / 2.8 | 0.64 / 2.1 |
| L27N4621- | 0.94 / 1.1 | 0.94 / 1.1 | 0.71 / 1.3 | 0.94 / 1.1 | 0.91 / 1.1 | 0.94 / 1.1 |

### Does the direction alone make the model loop?

Each direction pushed alone at a looper's layer, at the same norm as a neuron's push there (one median residual norm), against the loopers and the random neurons at that layer.

| layer | rep pushed: loop / coherence | obs pushed: loop / coherence | loopers there | random neurons there |
|---|---|---|---|---|
| 5 | 0.00 / 3.78 | 0.00 / 3.88 | L5N3578+ 0.37 / 2.38 | L5N8376- 0.02 / 3.32, L5N3578+ 0.37 / 2.38, L5N1649- 0.03 / 3.71, L5N1318- 0.02 / 4.09 |
| 11 | 0.03 / 3.26 | 0.00 / 3.83 | L11N5550+ 0.50 / 1.75 | – |
| 16 | 0.33 / 3.29 | 0.00 / 4.33 | L16N5515+ 0.54 / 1.94, L16N1885- 0.81 / 1.40, L16N5640+ 0.52 / 2.13 | L16N6890+ 0.00 / 4.11, L16N7815- 0.00 / 3.67, L16N230+ 0.00 / 2.57, L16N8086- 0.01 / 3.35 |
| 17 | 0.33 / 3.39 | 0.00 / 4.42 | L17N2418- 0.65 / 1.69 | L17N6534+ 0.09 / 2.34 |
| 18 | 0.20 / 3.43 | 0.23 / 2.88 | L18N1507- 0.73 / 1.76 | L18N1618+ 0.00 / 3.61 |
| 23 | 0.00 / 2.30 | 0.00 / 2.72 | L23N3253- 0.53 / 1.73, L23N4740+ 0.89 / 1.21 | L23N4969- 0.00 / 3.30, L23N8016+ 0.00 / 3.63 |
| 24 | 0.00 / 2.33 | 0.00 / 2.15 | L24N209- 0.94 / 1.16 | – |
| 25 | 0.09 / 2.66 | 0.00 / 2.41 | L25N596- 0.93 / 1.38 | L25N5180+ 0.01 / 3.20 |
| 26 | 0.45 / 2.09 | 0.34 / 2.13 | L26N4681- 0.70 / 1.95 | L26N8896- 0.00 / 3.63 |
| 27 | 0.00 / 2.84 | 0.00 / 3.06 | L27N4621- 0.94 / 1.12 | L27N4267+ 0.10 / 2.53 |
