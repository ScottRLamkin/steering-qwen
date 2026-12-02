"""Do the neurons that break the model share a looping direction?

Some single-neuron pushes in the robustness panel (``runs/robustness``) don't steer a trait: the
model loops ("for for for ..."), switches to Chinese, or writes gibberish. This study asks whether
the loopers' ``down_proj`` columns point along one residual direction that drives repetition, and
whether that direction is causal.

    uv run neurons loops label,directions,geometry     # classes, directions, columns against them
    uv run neurons loops causal,judge,report           # replies with the direction removed or ablated

Stages (outputs under ``--run-dir``, default ``runs/loops``; the panel, its bf16 replies and their
coherence ratings come from ``--panel-dir``, default ``runs/robustness``):

  label       labels.json    each distinct push (layer, neuron, sign) in the panel: the share of its
                             replies' tokens that repeat an earlier 4-gram (loop score), the share of
                             CJK characters, the judge's coherence, and a class: loop, language,
                             broken (anything else below coherence 2.5) or fluent
  directions  directions.pt  per layer, from the unsteered model:
                             ``rep``  the residual on text that repeats a short segment (periods of 1
                                      to 8 tokens) minus on the natural text at the same positions,
                                      from answers in the search runs (also per period and per half)
                             ``obs``  per push, the residual while reading that push's own replies
                                      (at positions inside a loop, and everywhere), and while reading
                                      the unsteered replies; a looper's ``obs`` direction is the other
                                      loopers' mean, so it never sees its own replies
                             the residual's mean, mean |h| and max |h| per dimension (massive
                             activations); eigenpairs of the final norm + unembedding's Gram matrix
  geometry    geometry.json  every push's column against those, as a percentile among all columns of
                             its layer: signed cosine with ``rep`` and ``obs`` and with the mean
                             residual, share of its weight on massive dimensions, gain into the
                             logits and share in their null space, how far the one token it pushes
                             hardest stands out (z over the vocabulary, read through the final norm
                             and unembedding), and where its replies' commonest token ranks among the
                             tokens it pushes; and whether each class's columns
                             resemble each other more than random columns of the same layers do
  causal      replies.json   greedy replies (as in the robustness study) for every non-fluent push and
                             some fluent ones: unchanged; with the direction projected out of the
                             push at the same norm; with the direction ablated from the residual
                             after every layer from 1 on (ablating layer 0's alone breaks the model);
                             with a random direction ablated (loopers); and each
                             direction pushed alone at a looper's layer, at a neuron's push norm
  judge       judge.json     the unsteered bf16 model rates every reply for coherence, and panel
                             neurons' replies for their trait(s)
  report      REPORT.md, summary.json
"""

import argparse
import collections
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
from torch import Tensor, nn

from .. import DEFAULT_MODEL
from .. import discovery as D
from .decoding import final_norm
from .evaluate import COHERENCE, JUDGE, judge_batch
from .gen import generate_batch
from .intervene import Intervention
from .robustness import edit, load_format
from .traits import describe

CJK = re.compile(r"[　-〿぀-ヿ㐀-䶿一-鿿가-힯＀-￯]")
CLASSES = ("loop", "language", "broken", "fluent")

DEFAULTS = {
    "panel_dir": "runs/robustness",
    "ngram": 4,
    "loop_reply": 0.5,  # a reply loops when this share of its tokens repeats an earlier n-gram
    "loop_share": 0.5,  # a push is a looper when this share of its replies loop
    "cjk": 0.3,  # ... or switches language when this share of its characters is CJK
    "broken": 2.5,  # ... or is broken when the judge's mean coherence is below this
    "n_texts": 128,
    "prefix": 16,  # natural answer tokens before the repeated segment
    "length": 64,  # answer tokens in every synthetic text
    "periods": [1, 2, 3, 5, 8],
    "skip": 4,  # first answer tokens left out when averaging over a reply
    "massive_ratio": 20.0,  # a dimension is massive when its max |h| exceeds this times the layer's median mean |h|
    "null_share": 0.1,  # the logits' null space: this share of the dimensions, with the smallest eigenvalues
    "ablate_from": 1,  # ablate from this layer on: layer 0's rep direction is mostly the largest-activation channel
    "n_fluent": 12,
    "n_null": 2000,
    "seed": 0,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ---- text measures ---------------------------------------------------------------------------------


def loop_mask(ids: list[int], n: int = 4) -> list[bool]:
    """True at token ``i`` when the ``n``-gram ending there already occurred earlier in ``ids``."""
    seen: set[tuple[int, ...]] = set()
    out = []
    for i in range(len(ids)):
        g = tuple(ids[i - n + 1 : i + 1]) if i >= n - 1 else None
        out.append(g is not None and g in seen)
        if g is not None:
            seen.add(g)
    return out


def loop_score(ids: list[int], n: int = 4) -> float:
    """Share of tokens that repeat an earlier ``n``-gram: about 0 for prose, near 1 for a loop."""
    m = loop_mask(ids, n)
    return sum(m) / len(m) if m else 0.0


def cjk_share(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(1 for c in chars if CJK.match(c)) / len(chars) if chars else 0.0


def classify(loop_frac: float, cjk: float, coherence: float, cfg: dict) -> str:
    if loop_frac >= cfg["loop_share"]:
        return "loop"
    if cjk >= cfg["cjk"]:
        return "language"
    if coherence < cfg["broken"]:
        return "broken"
    return "fluent"


def unit(v: Tensor) -> Tensor:
    return v / v.norm().clamp_min(1e-12)


# ---- hooks -----------------------------------------------------------------------------------------


class Residual:
    """Forward hooks: ``add`` a vector to a layer's MLP output, and ``ablate`` (remove the component
    along) a direction from a layer's output, the residual stream. Both map layer -> vector."""

    def __init__(self, layers: nn.ModuleList, add: dict[int, Tensor] | None = None,
                 ablate: dict[int, Tensor] | None = None) -> None:
        self.layers, self.add, self.ablate = layers, add or {}, ablate or {}
        self.handles: list = []

    def __enter__(self) -> "Residual":
        for L, v in self.add.items():
            self.handles.append(self.layers[L].mlp.down_proj.register_forward_hook(_adder(v)))
        for L, u in self.ablate.items():
            self.handles.append(self.layers[L].register_forward_hook(_ablator(u)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _adder(v: Tensor):
    def hook(mod, inp, out):
        return out + v.to(device=out.device, dtype=out.dtype)

    return hook


def _ablator(u: Tensor):
    u = unit(u.float())

    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        uu = u.to(h.device)
        hf = h.float()
        h2 = (hf - (hf @ uu)[..., None] * uu).to(h.dtype)
        return (h2, *out[1:]) if isinstance(out, tuple) else h2

    return hook


@torch.no_grad()
def residuals(model, layers: nn.ModuleList, ids: Tensor) -> Tensor:
    """Every decoder layer's output for a batch of equal-length sequences: ``[n_layers, B, T, d]``
    float32, on the model's device."""
    outs: list[Tensor | None] = [None] * len(layers)

    def rec(i: int):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            outs[i] = h.float()

        return hook

    hs = [layer.register_forward_hook(rec(i)) for i, layer in enumerate(layers)]
    try:
        model(input_ids=ids.to(model.device), use_cache=False, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    return torch.stack(outs)  # type: ignore[arg-type]


# ---- statistics ------------------------------------------------------------------------------------


def auc(pos: list[float], neg: list[float]) -> float:
    """P(a random ``pos`` value exceeds a random ``neg`` value), ties counting half."""
    if not pos or not neg:
        return float("nan")
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def auc_p(pos: list[float], neg: list[float], n: int = 5000, seed: int = 0) -> float:
    """Two-sided permutation p-value for :func:`auc` against 0.5."""
    if not pos or not neg:
        return float("nan")
    obs = abs(auc(pos, neg) - 0.5)
    allv = pos + neg
    rng = random.Random(seed)
    hit = 0
    for _ in range(n):
        rng.shuffle(allv)
        hit += abs(auc(allv[: len(pos)], allv[len(pos):]) - 0.5) >= obs - 1e-12
    return (hit + 1) / (n + 1)


# ---- the study -------------------------------------------------------------------------------------


class Study:
    def __init__(self, args: argparse.Namespace) -> None:
        self.dir = Path(args.run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.args = args
        p = self.dir / "config.json"
        if p.exists():
            self.cfg = json.loads(p.read_text())
        else:
            self.cfg = dict(DEFAULTS)
            if args.panel_dir is not None:
                self.cfg["panel_dir"] = str(args.panel_dir)
            for k in ("n_texts", "n_fluent"):
                if getattr(args, k, None) is not None:
                    self.cfg[k] = getattr(args, k)
            self.cfg["model"] = args.model or DEFAULT_MODEL
            p.write_text(json.dumps(self.cfg, indent=1))
        self.pdir = Path(self.cfg["panel_dir"])
        self.pcfg = json.loads((self.pdir / "config.json").read_text())
        self._model = None

    def load(self, name: str, default=None):
        p = self.dir / name
        return json.loads(p.read_text()) if p.exists() else default

    def save(self, name: str, obj) -> None:
        p = self.dir / name
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
        tmp.replace(p)

    def done(self, name: str) -> bool:
        if (self.dir / name).exists() and not self.args.force:
            log(f"{name}: exists")
            return True
        return False

    @property
    def model(self):
        if self._model is None:
            from ..model import find_decoder_layers

            t0 = time.time()
            tok, model = load_format("bf16", self.args.model or DEFAULT_MODEL, self.args.device)
            self._model = (tok, model, find_decoder_layers(model)[0])
            log(f"loaded bf16 in {time.time() - t0:.0f}s")
        return self._model

    @property
    def tok(self):
        if self._model is not None:
            return self._model[0]
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.args.model or DEFAULT_MODEL)

    def panel(self) -> list[dict]:
        return json.loads((self.pdir / "panel.json").read_text())

    def prompts(self) -> list[str]:
        return self.pcfg["questions"][: self.pcfg["n_prompts"]]

    def trait_prompts(self) -> dict[str, str]:
        out = {}
        for run in self.pcfg["study_runs"].values():
            out.update(json.loads((Path(run) / "config.json").read_text())["traits"])
        return out

    # stages

    def stage_label(self) -> None:
        if self.done("labels.json"):
            return
        tok, cfg = self.tok, self.cfg
        replies = json.loads((self.pdir / "bf16" / "replies.json").read_text())
        coh = json.loads((self.pdir / "bf16" / "coherence.json").read_text())

        def measure(reps: list[str]) -> dict:
            scores = [loop_score(tok.encode(r), cfg["ngram"]) for r in reps]
            return {
                "loop": sum(scores) / len(scores),
                "loop_frac": sum(s >= cfg["loop_reply"] for s in scores) / len(scores),
                "loop_scores": scores,
                "cjk": sum(cjk_share(r) for r in reps) / len(reps),
            }

        pushes: dict[str, dict] = {}
        for e in self.panel():
            k = e["key"]
            if k not in replies:
                continue
            if k not in pushes:
                c = coh.get(k)
                m = measure(replies[k])
                pushes[k] = {
                    "key": k, "layer": e["layer"], "neuron": e["neuron"], "sign": 1 if e["value"] > 0 else -1,
                    "value": e["value"], "median_norm": e["median_norm"], "kinds": [], "traits": [],
                    "coherence": sum(c) / len(c) if c else None, **m,
                }
                pushes[k]["class"] = classify(m["loop_frac"], m["cjk"], pushes[k]["coherence"] or 5.0, cfg)
            p = pushes[k]
            p["kinds"] = sorted(set(p["kinds"]) | {e["kind"]})
            if e["kind"] != "random":
                p["traits"].append([e["study"], e["trait"]])
        base = measure(replies["unsteered"])
        c = coh["unsteered"]
        out = {"unsteered": {**base, "coherence": sum(c) / len(c)}, "pushes": list(pushes.values())}
        self.save("labels.json", out)
        counts = {cl: sum(p["class"] == cl for p in pushes.values()) for cl in CLASSES}
        log(f"label: {len(pushes)} pushes, {counts}; unsteered loop score {base['loop']:.3f}")

    def natural_texts(self) -> list[tuple[str, str]]:
        """Answers from the search runs (every trait and plain), one per distinct text, shuffled."""
        seen, out = set(), []
        for run in self.pcfg["study_runs"].values():
            rc = json.loads((Path(run) / "config.json").read_text())
            answers = json.loads((Path(run) / "answers.json").read_text())
            for name, ans in answers.items():
                for q, a in zip(rc["questions"], ans):
                    if a not in seen:
                        seen.add(a)
                        out.append((q, a))
        random.Random(self.cfg["seed"]).shuffle(out)
        return out

    @torch.no_grad()
    def stage_directions(self) -> None:
        path = self.dir / "directions.pt"
        if path.exists() and not self.args.force:
            return log("directions.pt: exists")
        tok, model, layers = self.model
        cfg = self.cfg
        nL, d = len(layers), layers[0].mlp.down_proj.out_features
        P, pre_n, n_tok = cfg["periods"], cfg["prefix"], cfg["length"]
        t0 = time.time()
        rep = torch.zeros(len(P), 2, nL, d, dtype=torch.float64)
        cnt = [0, 0]
        mean = torch.zeros(nL, d, dtype=torch.float64)
        mabs = torch.zeros(nL, d, dtype=torch.float64)
        mx = torch.zeros(nL, d)
        n_pos = 0
        used = 0
        for q, a in self.natural_texts():
            if used >= cfg["n_texts"]:
                break
            ids, pre = D.encode_pair(tok, q, a)
            if len(ids) - pre < n_tok:
                continue
            ids = ids[: pre + n_tok]
            head = ids[: pre + pre_n]
            seqs = [ids] + [head + (ids[pre + pre_n : pre + pre_n + p] * (n_tok // p + 1))[: n_tok - pre_n] for p in P]
            H = residuals(model, layers, torch.tensor(seqs))  # [nL, 1 + len(P), T, d]
            half = used % 2
            for j, p in enumerate(P):
                s = pre + pre_n + max(2 * p, 8)
                rep[j, half] += (H[:, 1 + j, s:].mean(1) - H[:, 0, s:].mean(1)).cpu().double()
            cnt[half] += 1
            h0 = H[:, 0, 1:]
            mean += h0.sum(1).cpu().double()
            mabs += h0.abs().sum(1).cpu().double()
            mx = torch.maximum(mx, H[:, 0].abs().amax(1).cpu())
            n_pos += h0.shape[1]
            used += 1
            if used % 32 == 0:
                log(f"directions: {used} texts ({time.time() - t0:.0f}s)")
        halves = (rep / torch.tensor(cnt, dtype=torch.float64).view(1, 2, 1, 1)).float()  # [P, 2, nL, d]
        per_period = (rep.sum(1) / sum(cnt)).float()  # [P, nL, d]

        # what the unsteered model holds while reading each push's replies
        replies = json.loads((self.pdir / "bf16" / "replies.json").read_text())
        obs: dict[str, dict] = {}
        for k, reps in replies.items():
            sl = torch.zeros(nL, d, dtype=torch.float64)
            sa = torch.zeros(nL, d, dtype=torch.float64)
            nl = na = 0
            for q, r in zip(self.prompts(), reps):
                ids, pre = D.encode_pair(tok, q, r)
                if len(ids) - pre <= cfg["skip"]:
                    continue
                A = residuals(model, layers, torch.tensor([ids]))[:, 0, pre:]  # [nL, T_ans, d]
                m = torch.tensor(loop_mask(ids[pre:], cfg["ngram"]), device=A.device)
                sa += A[:, cfg["skip"]:].sum(1).cpu().double()
                na += A.shape[1] - cfg["skip"]
                if m.any():
                    sl += A[:, m].sum(1).cpu().double()
                    nl += int(m.sum())
            obs[k] = {"all": (sa / max(na, 1)).float(), "n_all": na,
                      "loop": (sl / nl).float() if nl else None, "n_loop": nl}
        log(f"directions: observed residuals for {len(obs)} conditions ({time.time() - t0:.0f}s)")

        # the logits' view of the residual: final norm's gain, then the unembedding
        norm = final_norm(model)
        w = norm(torch.ones(1, 1, d, dtype=model.dtype, device=model.device)).float()[0, 0]
        WU = model.get_output_embeddings().weight
        G = torch.zeros(d, d, device=WU.device)
        for s in range(0, WU.shape[0], 16384):
            E = WU[s : s + 16384].float() * w
            G += E.T @ E
        evals, evecs = torch.linalg.eigh(G.cpu().double())
        torch.save({
            "rep": per_period.mean(0), "rep_period": per_period, "rep_halves": halves, "periods": P,
            "n_texts": used, "mean": (mean / n_pos).float(), "mean_abs": (mabs / n_pos).float(), "max_abs": mx,
            "obs": obs, "gram_evals": evals.float(), "gram_evecs": evecs.float(),
        }, path)
        log(f"directions: {used} texts, saved in {time.time() - t0:.0f}s")

    def directions(self) -> dict:
        return torch.load(self.dir / "directions.pt", weights_only=False)

    def obs_dir(self, dirs: dict, pushes: list[dict], exclude: tuple[int, int] | None = None) -> Tensor:
        """Mean over loopers (other than neuron ``exclude``) of reading their loops minus reading the
        unsteered replies: ``[n_layers, d]``."""
        base = dirs["obs"]["unsteered"]["all"]
        vs = [dirs["obs"][p["key"]]["loop"] - base for p in pushes
              if p["class"] == "loop" and dirs["obs"][p["key"]]["loop"] is not None
              and (p["layer"], p["neuron"]) != exclude]
        return torch.stack(vs).mean(0)

    @torch.no_grad()
    def stage_geometry(self) -> None:
        if self.done("geometry.json"):
            return
        tok, model, layers = self.model
        cfg = self.cfg
        labels = self.load("labels.json")
        pushes = labels["pushes"]
        dirs = self.directions()
        dev = model.device
        nL, d = dirs["rep"].shape
        rep = dirs["rep"]
        obs_all = self.obs_dir(dirs, pushes)
        med_abs = dirs["mean_abs"].median(1).values  # [nL]
        massive = [torch.nonzero(dirs["max_abs"][L] > cfg["massive_ratio"] * med_abs[L]).flatten().tolist()
                   for L in range(nL)]
        evals, evecs = dirs["gram_evals"].to(dev), dirs["gram_evecs"].to(dev)
        k_null = max(1, int(cfg["null_share"] * d))
        U_null = evecs[:, :k_null]
        G = (evecs * evals) @ evecs.T
        g_scale = evals.sum() / d

        layer_info = {}
        for L in range(nL):
            hs = dirs["rep_halves"][:, :, L].mean(0)  # [2, d]
            pp = dirs["rep_period"][:, L]
            layer_info[L] = {
                "rep_norm": float(rep[L].norm()), "mean_norm": float(dirs["mean"][L].norm()),
                "rep_split_half_cos": float(unit(hs[0]) @ unit(hs[1])),
                "rep_period_cos": [[float(unit(pp[i]) @ unit(pp[j])) for j in range(len(pp))] for i in range(len(pp))],
                "rep_obs_cos": float(unit(rep[L]) @ unit(obs_all[L])),
                "rep_mean_cos": float(unit(rep[L]) @ unit(dirs["mean"][L])),
                "obs_mean_cos": float(unit(obs_all[L]) @ unit(dirs["mean"][L])),
                "massive_dims": massive[L],
            }

        # each column's direct effect on the logits: through the final norm's gain and the unembedding
        w_eff = final_norm(model)(torch.ones(1, 1, d, dtype=model.dtype, device=dev)).float()[0, 0]
        WU = model.get_output_embeddings().weight
        Ueff = torch.empty_like(WU)
        for b0 in range(0, WU.shape[0], 16384):
            Ueff[b0 : b0 + 16384] = (WU[b0 : b0 + 16384].float() * w_eff).to(WU.dtype)
        replies = json.loads((self.pdir / "bf16" / "replies.json").read_text())
        common = {}
        for p in pushes:
            cnt = collections.Counter(t for r in replies[p["key"]] for t in tok.encode(r))
            common[p["key"]] = cnt.most_common(1)[0][0] if cnt else None

        cols: dict[int, Tensor] = {}
        rows = []
        for L in sorted({p["layer"] for p in pushes}):
            W = layers[L].mlp.down_proj.weight.float()
            C = W / W.norm(dim=0, keepdim=True)  # [d, F]
            cols[L] = C.T.contiguous().half()  # [F, d], for the pairwise null
            tz = torch.empty(2, C.shape[1], device=dev)  # how far the top token stands out, for +col and -col
            for b0 in range(0, C.shape[1], 512):
                Z = (Ueff @ C[:, b0 : b0 + 512].to(Ueff.dtype)).float()  # [V, b]
                mu, sd = Z.mean(0), Z.std(0)
                tz[0, b0 : b0 + 512] = (Z.max(0).values - mu) / sd
                tz[1, b0 : b0 + 512] = (mu - Z.min(0).values) / sd
            unsigned = {
                "massive": (C[massive[L]] ** 2).sum(0) if massive[L] else torch.zeros(C.shape[1], device=dev),
                "gain": (((G @ C) * C).sum(0) / g_scale).sqrt(),
                "null": ((U_null.T @ C) ** 2).sum(0),
            }
            signed = {"rep": C.T @ unit(rep[L]).to(dev), "mean": C.T @ unit(dirs["mean"][L]).to(dev)}
            for p in (p for p in pushes if p["layer"] == L):
                n, s = p["neuron"], p["sign"]
                own = dict(signed)
                own["obs"] = C.T @ unit(self.obs_dir(dirs, pushes, (L, n))[L]).to(dev)
                row = {"key": p["key"]}
                for name, x in own.items():
                    v = s * x[n]
                    row[name] = float(v)
                    row[name + "_pct"] = float(((x < v).float().mean() + (-x < v).float().mean()) / 2)
                for name, x in unsigned.items():
                    row[name] = float(x[n])
                    row[name + "_pct"] = float((x < x[n]).float().mean())
                v = tz[0 if s > 0 else 1, n]
                row["token_z"] = float(v)
                row["token_z_pct"] = float((tz.flatten() < v).float().mean())
                z = (Ueff @ (s * C[:, n]).to(Ueff.dtype)).float()
                z = (z - z.mean()) / z.std()
                row["top_tokens"] = [tok.decode([i]) for i in z.topk(5).indices.tolist()]
                t = common[p["key"]]
                if t is not None:
                    row["reply_token"] = tok.decode([t])
                    row["reply_token_rank"] = int((z > z[t]).sum())
                    row["reply_token_z"] = float(z[t])
                rows.append(row)

        # do a class's columns point the same way, more than random columns of the same layers?
        gen = torch.Generator().manual_seed(cfg["seed"])
        pairwise = {}
        for cl in (*CLASSES, "random"):
            grp = [p for p in pushes if (p["class"] == cl if cl != "random" else "random" in p["kinds"])]
            if len(grp) < 3:
                continue
            V = torch.stack([p["sign"] * cols[p["layer"]][p["neuron"]].float() for p in grp])
            same = torch.tensor([[(a["layer"], a["neuron"]) == (b["layer"], b["neuron"]) for b in grp] for a in grp])
            keep = torch.triu(~same, 1).to(dev)
            obs_m = float((V @ V.T)[keep].mean())
            null = torch.zeros(cfg["n_null"])
            for b in range(0, cfg["n_null"], 250):
                nb = min(250, cfg["n_null"] - b)
                R = torch.stack([cols[p["layer"]][torch.randint(cols[p["layer"]].shape[0], (nb,), generator=gen).to(dev)].float()
                                 for p in grp], 1)  # [nb, n, d]
                null[b : b + nb] = torch.einsum("bid,bjd->bij", R, R)[:, keep].mean(1).cpu()
            pairwise[cl] = {"n": len(grp), "mean_cos": obs_m, "null_mean": float(null.mean()), "null_sd": float(null.std()),
                            "p": float(((null >= obs_m).sum() + 1) / (cfg["n_null"] + 1))}
        self.save("geometry.json", {"pushes": rows, "layers": layer_info, "pairwise": pairwise, "k_null": k_null})
        log(f"geometry: {len(rows)} pushes; pairwise {json.dumps({k: round(v['mean_cos'], 3) for k, v in pairwise.items()})}")

    def causal_set(self, pushes: list[dict]) -> list[dict]:
        bad = [p for p in pushes if p["class"] != "fluent"]
        good = sorted((p for p in pushes if p["class"] == "fluent" and "top" in p["kinds"]), key=lambda p: (p["layer"], p["key"]))
        n = self.cfg["n_fluent"]
        if len(good) > n:
            good = [good[round(i * (len(good) - 1) / (n - 1))] for i in range(n)] if n > 1 else good[:1]
        return bad + good

    def conditions(self) -> dict[str, dict]:
        """name -> {"push": key or None, "edits": [...], "add": {L: v}, "ablate": {L: u}}."""
        tok, model, layers = self.model
        labels = self.load("labels.json")
        pushes = labels["pushes"]
        dirs = self.directions()
        nL, d = dirs["rep"].shape
        g = torch.Generator().manual_seed(self.cfg["seed"])
        lay = range(self.cfg.get("ablate_from", 1), nL)
        U = {"rep": {L: unit(dirs["rep"][L]) for L in lay},
             "rand": {L: unit(torch.randn(d, generator=g)) for L in lay}}
        obs_full = self.obs_dir(dirs, pushes)
        U["obs"] = {L: unit(obs_full[L]) for L in lay}
        panel = {e["key"]: e for e in self.panel()}
        conds: dict[str, dict] = {"unsteered": {"push": None, "edits": [], "add": {}, "ablate": {}}}
        for name in ("rep", "obs", "rand"):
            conds[f"ablate:{name}"] = {"push": None, "edits": [], "add": {}, "ablate": U[name]}
        for p in self.causal_set(pushes):
            k, L, n = p["key"], p["layer"], p["neuron"]
            e = panel[k]
            v = e["value"] * layers[L].mlp.down_proj.weight[:, n].float().cpu()
            conds[k] = {"push": k, "edits": [edit(e)], "add": {}, "ablate": {}}
            own = {"rep": U["rep"]}
            ob = self.obs_dir(dirs, pushes, (L, n))
            own["obs"] = {i: unit(ob[i]) for i in lay}
            for name, dirs_ in own.items():
                u = dirs_[L]
                v2 = v - (v @ u) * u
                conds[f"proj:{name}|{k}"] = {"push": k, "edits": [], "add": {L: v2 * v.norm() / v2.norm()}, "ablate": {}}
                conds[f"ablate:{name}|{k}"] = {"push": k, "edits": [edit(e)], "add": {}, "ablate": dirs_}
            if p["class"] == "loop":
                conds[f"ablate:rand|{k}"] = {"push": k, "edits": [edit(e)], "add": {}, "ablate": U["rand"]}
        med = {p["layer"]: p["median_norm"] for p in pushes}
        for L in sorted({p["layer"] for p in pushes if p["class"] == "loop"}):
            for name in ("rep", "obs"):
                conds[f"push:{name}@L{L}"] = {"push": None, "edits": [], "add": {L: U[name][L] * med[L]}, "ablate": {}}
        return conds

    def stage_causal(self) -> None:
        tok, model, layers = self.model
        conds = self.conditions()
        res = {} if self.args.force else (self.load("replies.json") or {})
        todo = [k for k in conds if k not in res]
        prompts = self.prompts()
        t0 = time.time()
        for i, k in enumerate(todo):
            c = conds[k]
            with Intervention(layers, c["edits"]), Residual(layers, c["add"], c["ablate"]):
                res[k] = generate_batch(model, tok, prompts, max_new_tokens=self.pcfg["reply_tokens"],
                                        recent_penalty=1.05, batch_size=len(prompts))
            if (i + 1) % 5 == 0 or i + 1 == len(todo):
                self.save("replies.json", res)
                log(f"causal: {i + 1}/{len(todo)} ({time.time() - t0:.0f}s) {k}: {res[k][0][:60]!r}")
        self.save("conditions.json", {k: c["push"] for k, c in conds.items()})

    def stage_judge(self) -> None:
        tok, model, _ = self.model
        replies = self.load("replies.json")
        conds = self.load("conditions.json")
        labels = {p["key"]: p for p in self.load("labels.json")["pushes"]}
        tp = self.trait_prompts()
        res = {} if self.args.force else (self.load("judge.json") or {"coherence": {}, "trait": {}})
        t0 = time.time()
        todo = [k for k in replies if k not in res["coherence"]]
        if todo:
            scores = judge_batch(model, tok, [COHERENCE.format(text=r[:1500]) for k in todo for r in replies[k]])
            for i, k in enumerate(todo):
                n = len(replies[k])
                res["coherence"][k] = scores[i * n : (i + 1) * n]
            self.save("judge.json", res)
            log(f"judge: coherence of {len(todo)} conditions ({time.time() - t0:.0f}s)")
        traits = sorted({t for p in labels.values() for _, t in p["traits"]})
        jobs = []
        for k in replies:
            push = conds.get(k)
            ts = traits if k == "unsteered" else ([t for _, t in labels[push]["traits"]] if push else [])
            jobs += [(k, t) for t in sorted(set(ts)) if t not in res["trait"].get(k, {})]
        if jobs:
            texts = [JUDGE.format(trait=t, desc=describe(tp[t]), text=r[:1500]) for k, t in jobs for r in replies[k]]
            scores = judge_batch(model, tok, texts)
            i = 0
            for k, t in jobs:
                n = len(replies[k])
                res["trait"].setdefault(k, {})[t] = scores[i : i + n]
                i += n
            self.save("judge.json", res)
            log(f"judge: {len(texts)} trait ratings ({time.time() - t0:.0f}s)")


STAGES = ("label", "directions", "geometry", "causal", "judge", "report")


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("stages", help=f"comma-separated: {', '.join(STAGES)}")
    p.add_argument("--run-dir", type=Path, default=Path("runs/loops"))
    p.add_argument("--panel-dir", type=Path, default=None, help="the robustness run (default runs/robustness)")
    p.add_argument("--model", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--n-texts", type=int, default=None, help="natural texts for the repetition direction (default 128)")
    p.add_argument("--n-fluent", type=int, default=None, help="fluent pushes in the causal test (default 12)")


def run(args: argparse.Namespace) -> None:
    stages = [s for s in args.stages.split(",") if s]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"unknown stage(s) {bad}; choose from {STAGES}")
    study = Study(args)
    for s in stages:
        log(f"loops: {s}")
        if s == "report":
            from .loops_report import write_report

            write_report(args.run_dir)
        else:
            getattr(study, f"stage_{s}")()
