"""REPORT.md and summary.json for ``neurons loops``: do the neurons that break the model share a
looping direction? See :mod:`steering_llms.neurons.loops` for the stages and their files."""

import json
import math
import random
from pathlib import Path

from .loops import CLASSES, auc, auc_p, loop_score
from .robustness_report import fmt, mean, median, perm_p, spearman

METRICS = [
    ("rep", True, "cos with the repetition direction (synthetic repeats)"),
    ("obs", True, "cos with the observed loop direction (other loopers' replies)"),
    ("mean", True, "cos with the mean residual"),
    ("massive", False, "share of the column on massive dimensions"),
    ("gain", False, "gain into the logits (1 = average direction)"),
    ("null", False, "share in the logits' null space"),
    ("token_z", False, "how far the one token it pushes hardest stands out (z)"),
]
COND_ORDER = ["orig", "proj:rep", "ablate:rep", "proj:obs", "ablate:obs", "ablate:rand"]
COND_LABEL = {
    "orig": "the push", "proj:rep": "push minus its rep part", "ablate:rep": "push, rep ablated at every layer",
    "proj:obs": "push minus its obs part", "ablate:obs": "push, obs ablated at every layer",
    "ablate:rand": "push, random direction ablated",
}


def _j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def sign_flip_p(d: list[float], n: int = 10000, seed: int = 0) -> float:
    """Two-sided sign-flip permutation p-value for the mean of paired differences ``d``."""
    d = [x for x in d if x is not None and not math.isnan(x)]
    if not d:
        return float("nan")
    obs = abs(sum(d) / len(d))
    rng = random.Random(seed)
    hit = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d) / len(d)) >= obs - 1e-12 for _ in range(n))
    return (hit + 1) / (n + 1)


def pval(p: float) -> str:
    if p is None or math.isnan(p):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_report(run_dir: Path) -> None:
    from transformers import AutoTokenizer

    from .. import DEFAULT_MODEL

    run_dir = Path(run_dir)
    cfg = _j(run_dir / "config.json")
    labels = _j(run_dir / "labels.json")
    geo = _j(run_dir / "geometry.json")
    replies = _j(run_dir / "replies.json") or {}
    conds = _j(run_dir / "conditions.json") or {}
    judge = _j(run_dir / "judge.json") or {"coherence": {}, "trait": {}}
    model_id = cfg.get("model") or DEFAULT_MODEL
    tok = AutoTokenizer.from_pretrained(model_id)
    n = cfg["ngram"]
    pushes = labels["pushes"]
    by_key = {p["key"]: p for p in pushes}
    grow = {r["key"]: r for r in geo["pushes"]} if geo else {}

    def cls(p: dict) -> str:
        return p["class"]

    out: list[str] = []
    w = out.append
    w("# Do the neurons that break the model share a looping direction?\n")
    w("Written by `neurons loops report`. Definitions are in `src/steering_llms/neurons/loops.py`.\n")

    # ---- 1. classes
    w("## 1. Which pushes break the model, and how\n")
    w(f"Every distinct push in the robustness panel ({len(pushes)}: {sum('random' not in p['kinds'] for p in pushes)} "
      f"found by the searches, {sum('random' in p['kinds'] for p in pushes)} random), classed from its 8 bf16 replies:\n")
    w(f"- **loop**: at least {cfg['loop_share']:.0%} of its replies have {cfg['loop_reply']:.0%} or more of their tokens "
      f"repeating an earlier {n}-gram;")
    w(f"- **language**: otherwise, at least {cfg['cjk']:.0%} of its characters are Chinese, Japanese or Korean;")
    w(f"- **broken**: otherwise, the bf16 judge's mean coherence is below {cfg['broken']};")
    w("- **fluent**: everything else.\n")
    u = labels["unsteered"]
    w(f"Unsteered replies: loop score {u['loop']:.2f}, coherence {u['coherence']:.2f}.\n")
    w("| class | pushes (random) | layers | loop score | coherence | examples |")
    w("|---|---|---|---|---|---|")
    for c in CLASSES:
        g = [p for p in pushes if cls(p) == c]
        if not g:
            continue
        lay = sorted(p["layer"] for p in g)
        ex = ", ".join(p["key"] for p in sorted(g, key=lambda p: -p["loop"])[:4])
        w(f"| {c} | {len(g)} ({sum('random' in p['kinds'] for p in g)}) | {lay[0]}–{lay[-1]}, median {median(lay):.0f} | "
          f"{mean(p['loop'] for p in g):.2f} | {mean(p['coherence'] for p in g):.2f} | {ex} |")
    w("")

    # ---- 2. directions
    if geo:
        w("## 2. The directions\n")
        w("- **rep**: the unsteered model's residual on text that repeats a short segment of a real answer, minus "
          "its residual on the real answer at the same positions; averaged over periods "
          f"{', '.join(map(str, cfg['periods']))} tokens and {cfg['n_texts']} answers.")
        w("- **obs**: the unsteered model's residual while reading the loopers' own replies, at positions inside a "
          "loop, minus while reading the unsteered replies. For a looper it is the other loopers' mean.\n")
        w("| layer | ‖rep‖ | ‖mean residual‖ | rep split-half cos | rep: mean cos between periods | cos(rep, obs) | cos(rep, mean) | massive dims |")
        w("|---|---|---|---|---|---|---|---|")
        shown = sorted({p["layer"] for p in pushes} | {0, 31} & set(map(int, geo["layers"])))
        for L in shown:
            li = geo["layers"][str(L)]
            pc = li["rep_period_cos"]
            off = [pc[i][j] for i in range(len(pc)) for j in range(len(pc)) if i < j]
            w(f"| {L} | {li['rep_norm']:.1f} | {li['mean_norm']:.1f} | {li['rep_split_half_cos']:.2f} | {mean(off):.2f} | "
              f"{li['rep_obs_cos']:+.2f} | {li['rep_mean_cos']:+.2f} | {len(li['massive_dims'])} |")
        w("")

        # ---- 3. alignment
        w("## 3. Do the breakers' columns point along the direction?\n")
        w("Each push's column (times the sign of its push) against each measure, as a percentile among all 9216 "
          "columns of its layer, both signs for the signed measures (50 = typical, 100 = the most aligned "
          "column of the layer). AUC compares loopers with fluent pushes (0.5 = no difference; p by permutation). "
          "ρ is Spearman's between the percentile and the loop score, over all pushes and over the random ones only.\n")
        w("| measure | loop | language | broken | fluent | random | AUC loop vs fluent (p) | ρ with loop score, all (p) | ρ, random only (p) |")
        w("|---|---|---|---|---|---|---|---|---|")
        summary_align = {}
        for m, signed, label in METRICS:
            vals = {c: [100 * grow[p["key"]][m + "_pct"] for p in pushes if cls(p) == c and p["key"] in grow] for c in CLASSES}
            rnd = [100 * grow[p["key"]][m + "_pct"] for p in pushes if "random" in p["kinds"]]
            a, ap = auc(vals["loop"], vals["fluent"]), auc_p(vals["loop"], vals["fluent"])
            xs = [grow[p["key"]][m + "_pct"] for p in pushes]
            ys = [p["loop"] for p in pushes]
            rr = [p for p in pushes if "random" in p["kinds"]]
            rho, rp = spearman(xs, ys), perm_p(xs, ys, n=2000)
            rho_r = spearman([grow[p["key"]][m + "_pct"] for p in rr], [p["loop"] for p in rr]) if len(rr) > 3 else float("nan")
            rp_r = perm_p([grow[p["key"]][m + "_pct"] for p in rr], [p["loop"] for p in rr], n=2000) if len(rr) > 3 else float("nan")
            cells = " | ".join(f"{median(vals[c]):.0f}" if vals[c] else "–" for c in CLASSES)
            w(f"| {label} | {cells} | {median(rnd):.0f} | {a:.2f} ({pval(ap)}) | {fmt(rho)} ({pval(rp)}) | {fmt(rho_r)} ({pval(rp_r)}) |")
            summary_align[m] = {"median_pct": {c: median(vals[c]) for c in CLASSES}, "auc_loop_fluent": a, "auc_p": ap,
                                "rho_loop": rho, "rho_p": rp, "rho_random": rho_r, "rho_random_p": rp_r}
        w("\nMedian percentile per class; the cosines themselves for the loopers:\n")
        w("'Push along rep' is how far the push moves the residual along the repetition direction, as a share of "
          "the shift the unsteered model itself makes when it reads repeating text (‖rep‖ at that layer).\n")
        w("| looper | layer | loop score | cos rep (pct) | push along rep / ‖rep‖ | cos obs (pct) | cos mean residual (pct) | massive share (pct) |")
        w("|---|---|---|---|---|---|---|---|")
        for p in sorted((p for p in pushes if cls(p) == "loop"), key=lambda p: p["layer"]):
            g = grow[p["key"]]
            share = g["rep"] * p["median_norm"] / geo["layers"][str(p["layer"])]["rep_norm"]
            w(f"| {p['key']}{' (random)' if 'random' in p['kinds'] else ''} | {p['layer']} | {p['loop']:.2f} | "
              f"{g['rep']:+.3f} ({100 * g['rep_pct']:.0f}) | {share:+.0%} | {g['obs']:+.3f} ({100 * g['obs_pct']:.0f}) | "
              f"{g['mean']:+.3f} ({100 * g['mean_pct']:.0f}) | {g['massive']:.3f} ({100 * g['massive_pct']:.0f}) |")
        w("")
        if "token_z" in next(iter(grow.values()), {}):
            w("### Which loopers push one word?\n")
            w("Each looper's column read straight through the final norm and the unembedding: the tokens it pushes "
              "hardest, how far the top one stands out (z over the vocabulary; percentile among its layer's columns), "
              "and where the commonest token of its replies ranks among all the tokens it pushes.\n")
            w("| looper | layer | pushes hardest | top z (pct) | commonest reply token | its rank | loop score: push → obs ablated |")
            w("|---|---|---|---|---|---|---|")
            for p in sorted((p for p in pushes if cls(p) == "loop"), key=lambda p: p["layer"]):
                g = grow[p["key"]]
                toks = ", ".join(f"`{t.strip() or repr(t)}`" for t in g["top_tokens"][:4])
                ab = f"ablate:obs|{p['key']}"
                ab_cell = f"{p['loop']:.2f} → {mean(loop_score(tok.encode(t), n) for t in replies[ab]):.2f}" if ab in replies else "–"
                w(f"| {p['key']} | {p['layer']} | {toks} | {g['token_z']:.1f} ({100 * g['token_z_pct']:.0f}) | "
                  f"`{g.get('reply_token', '').strip() or repr(g.get('reply_token', ''))}` | {g.get('reply_token_rank', '–')} | {ab_cell} |")
            w("")

        w("### Do a class's columns resemble each other?\n")
        w("Mean signed cosine between the pushes of a class (distinct neurons), against the same mean for random "
          f"columns drawn from the same layers ({cfg['n_null']} draws).\n")
        w("| class | pushes | mean cos | random columns, same layers: mean ± sd | p (one-sided) |")
        w("|---|---|---|---|---|")
        for c, r in geo["pairwise"].items():
            w(f"| {c} | {r['n']} | {r['mean_cos']:+.3f} | {r['null_mean']:+.3f} ± {r['null_sd']:.3f} | {pval(r['p'])} |")
        w("")
    else:
        summary_align = {}

    # ---- 4. causal
    summary_causal = {}
    if replies:
        ls = {k: [loop_score(tok.encode(r), n) for r in v] for k, v in replies.items()}
        coh = judge.get("coherence", {})
        tr = judge.get("trait", {})

        def m_loop(k):
            return mean(ls[k]) if k in ls else float("nan")

        def m_coh(k):
            return mean(coh[k]) if k in coh else float("nan")

        def gain(k, push):
            ts = sorted({t for _, t in by_key[push]["traits"]})
            if not ts or k not in tr:
                return float("nan")
            return mean([mean(tr[k][t]) - mean(tr["unsteered"][t]) for t in ts if t in tr[k] and t in tr.get("unsteered", {})])

        def cname(c: str, k: str) -> str:
            return k if c == "orig" else f"{c}|{k}"

        w("## 4. Is the direction causal?\n")
        w("Greedy replies to the robustness study's 8 prompts (80 tokens, the same penalty), for every non-fluent "
          f"push and {cfg['n_fluent']} fluent ones found by the searches:\n")
        for c in COND_ORDER:
            w(f"- **{c}**: {COND_LABEL[c]}")
        w("\n'Minus its part' keeps the push's norm. 'Ablated' removes the direction from the residual after every "
          f"layer from {cfg.get('ablate_from', 1)} on, as in directional ablation (Arditi et al. 2024); layer 0's "
          "repetition direction is mostly the model's largest-activation channel (dimension 0), and ablating it "
          "there alone breaks the model.\n")
        ctrl = [("unsteered", "unsteered"), ("ablate:rep", "rep ablated, no push"), ("ablate:obs", "obs ablated, no push"),
                ("ablate:rand", "random direction ablated, no push")]
        w("**Controls, no neuron pushed:**\n")
        w("| condition | loop score | coherence |")
        w("|---|---|---|")
        for k, lab in ctrl:
            if k in replies:
                w(f"| {lab} | {m_loop(k):.2f} | {m_coh(k):.2f} |")
        w("")
        cset = sorted({p for p in conds.values() if p}, key=lambda k: (CLASSES.index(by_key[k]["class"]), by_key[k]["layer"]))
        w("**Mean over each class's pushes** (loop score / coherence / judged trait gain over unsteered):\n")
        w("| class | pushes | " + " | ".join(COND_ORDER) + " |")
        w("|---|---|" + "---|" * len(COND_ORDER))
        for c in CLASSES:
            ks = [k for k in cset if by_key[k]["class"] == c]
            if not ks:
                continue
            cells = []
            for cc in COND_ORDER:
                names = [cname(cc, k) for k in ks if cname(cc, k) in replies]
                if not names:
                    cells.append("–")
                    continue
                lo = mean(m_loop(x) for x in names)
                co = mean(m_coh(x) for x in names)
                ga = mean(gain(x, k) for x, k in zip(names, [k for k in ks if cname(cc, k) in replies]))
                cells.append(f"{lo:.2f} / {co:.2f} / {fmt(ga)}")
                summary_causal.setdefault(c, {})[cc] = {"loop": lo, "coherence": co, "trait_gain": ga, "n": len(names)}
            w(f"| {c} | {len(ks)} | " + " | ".join(cells) + " |")
        w("")
        loopers = [k for k in cset if by_key[k]["class"] == "loop"]
        if loopers:
            w("**Paired changes for the loopers** (condition minus the push alone; p by sign-flip permutation):\n")
            w("| condition | Δ loop score | p | Δ coherence | p |")
            w("|---|---|---|---|---|")
            for cc in COND_ORDER[1:]:
                pairs = [(k, cname(cc, k)) for k in loopers if cname(cc, k) in replies]
                if not pairs:
                    continue
                dl = [m_loop(x) - m_loop(k) for k, x in pairs]
                dc = [m_coh(x) - m_coh(k) for k, x in pairs]
                w(f"| {cc} | {mean(dl):+.2f} | {pval(sign_flip_p(dl))} | {fmt(mean(dc))} | {pval(sign_flip_p(dc))} |")
                summary_causal.setdefault("loop_paired", {})[cc] = {"d_loop": mean(dl), "p_loop": sign_flip_p(dl),
                                                                     "d_coh": mean(dc), "p_coh": sign_flip_p(dc)}
            w("")
            w("**Each looper** (loop score / coherence):\n")
            w("| looper | " + " | ".join(COND_ORDER) + " |")
            w("|---|" + "---|" * len(COND_ORDER))
            for k in loopers:
                cells = [f"{m_loop(cname(cc, k)):.2f} / {m_coh(cname(cc, k)):.1f}" if cname(cc, k) in replies else "–" for cc in COND_ORDER]
                w(f"| {k} | " + " | ".join(cells) + " |")
            w("")

        pushed = sorted((k for k in replies if k.startswith("push:")), key=lambda k: (int(k.split("@L")[1]), k))
        if pushed:
            w("### Does the direction alone make the model loop?\n")
            w("Each direction pushed alone at a looper's layer, at the same norm as a neuron's push there "
              "(one median residual norm), against the loopers and the random neurons at that layer.\n")
            w("| layer | rep pushed: loop / coherence | obs pushed: loop / coherence | loopers there | random neurons there |")
            w("|---|---|---|---|---|")
            for L in sorted({int(k.split("@L")[1]) for k in pushed}):
                def cell(k):
                    return f"{m_loop(k):.2f} / {m_coh(k):.2f}" if k in replies else "–"
                lp = [p for p in pushes if p["layer"] == L and cls(p) == "loop"]
                rp = [p for p in pushes if p["layer"] == L and "random" in p["kinds"]]
                lcell = ", ".join(f"{p['key']} {p['loop']:.2f} / {p['coherence']:.2f}" for p in lp) or "–"
                rcell = ", ".join(f"{p['key']} {p['loop']:.2f} / {p['coherence']:.2f}" for p in rp) or "–"
                w(f"| {L} | {cell(f'push:rep@L{L}')} | {cell(f'push:obs@L{L}')} | {lcell} | {rcell} |")
                summary_causal.setdefault("pushed", {})[L] = {"rep": [m_loop(f"push:rep@L{L}"), m_coh(f"push:rep@L{L}")],
                                                              "obs": [m_loop(f"push:obs@L{L}"), m_coh(f"push:obs@L{L}")]}
            w("")

    (run_dir / "REPORT.md").write_text("\n".join(out))
    (run_dir / "summary.json").write_text(json.dumps(
        {"classes": {c: [p["key"] for p in pushes if cls(p) == c] for c in CLASSES}, "alignment": summary_align,
         "pairwise": geo["pairwise"] if geo else None, "causal": summary_causal}, indent=1))
