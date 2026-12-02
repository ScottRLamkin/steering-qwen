"""The looping-direction study: text measures, the residual hooks, and every stage end to end on the
tiny model with a made-up robustness panel."""

import json

import pytest
import torch
from transformers import AutoModelForCausalLM

from steering_llms.model import find_decoder_layers
from steering_llms.neurons import cli
from steering_llms.neurons.intervene import Edit, Intervention
from steering_llms.neurons.loops import Residual, auc, cjk_share, classify, loop_mask, loop_score, residuals
from steering_llms.neurons.sites import Site


def test_loop_mask_marks_repeated_ngrams():
    ids = [1, 2, 3, 4] * 3
    assert loop_mask(ids, 4) == [False] * 7 + [True] * 5
    assert loop_score(ids, 4) == pytest.approx(5 / 12)
    assert loop_score([5] * 10, 4) == pytest.approx(6 / 10)
    assert loop_score(list(range(20)), 4) == 0.0
    assert loop_score([], 4) == 0.0


def test_cjk_share_and_classes():
    assert cjk_share("你好 ab") == pytest.approx(0.5)
    assert cjk_share("hello") == 0.0
    cfg = {"loop_share": 0.5, "cjk": 0.3, "broken": 2.5}
    assert classify(0.6, 0.9, 1.0, cfg) == "loop"
    assert classify(0.2, 0.9, 4.0, cfg) == "language"
    assert classify(0.2, 0.0, 2.0, cfg) == "broken"
    assert classify(0.2, 0.0, 3.0, cfg) == "fluent"


def test_auc():
    assert auc([3, 4], [1, 2]) == 1.0
    assert auc([1, 2], [3, 4]) == 0.0
    assert auc([1, 2], [1, 2]) == 0.5


def _tiny(tiny_dir):
    model = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).eval()
    return model, find_decoder_layers(model)[0]


def test_ablation_removes_the_direction(tiny_dir):
    model, layers = _tiny(tiny_dir)
    d = layers[0].mlp.down_proj.out_features
    u = torch.randn(d)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    plain = residuals(model, layers, ids)
    with Residual(layers, ablate={L: u for L in range(len(layers))}):
        H = residuals(model, layers, ids)
    uu = u / u.norm()
    assert (plain @ uu).abs().max() > 1e-3
    assert (H @ uu).abs().max() < 1e-4


def test_adding_a_column_is_the_neuron_push(tiny_dir):
    """A push of ``value`` at a neuron's down_proj input equals adding ``value * column`` after down_proj."""
    model, layers = _tiny(tiny_dir)
    L, n, value = 1, 7, 3.0
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with Intervention(layers, [Edit(L, [n], "add", value, Site.DOWN_IN)]):
        a = model(input_ids=ids).logits
    col = layers[L].mlp.down_proj.weight[:, n].detach()
    with Residual(layers, add={L: value * col}):
        b = model(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-4)


@pytest.mark.slow
def test_stages_end_to_end(tiny_dir, tmp_path):
    study = tmp_path / "study"
    study.mkdir()
    qs = ["What is your favourite colour?", "Tell me about the sea.", "How do I cook rice?"]
    long = " ".join(f"word{i} and then some more text" for i in range(20))
    (study / "config.json").write_text(json.dumps({"traits": {"pirate": "You are a pirate. Never break character."},
                                                   "questions": qs}))
    (study / "answers.json").write_text(json.dumps({"plain": [long + " a", long + " b", long + " c"],
                                                    "pirate": [long + " arr", long + " matey", long + " ye"]}))
    panel_dir = tmp_path / "panel"
    (panel_dir / "bf16").mkdir(parents=True)
    prompts = ["Hello?", "Why is the sky blue?"]
    (panel_dir / "config.json").write_text(json.dumps({"questions": prompts, "n_prompts": 2, "reply_tokens": 6,
                                                       "study_runs": {"s": str(study)}}))
    entries = [
        ("L1N3+", 1, 3, 2.0, "top", "pirate"),
        ("L2N5-", 2, 5, -2.0, "top", "pirate"),
        ("L2N9+", 2, 9, 2.0, "top", "pirate"),
        ("L3N1+", 3, 1, 2.0, "random", None),
    ]
    panel = [{"key": k, "layer": L, "neuron": nn, "value": v, "median_norm": 1.0, "kind": kind, "study": "s",
              "trait": t, "dose": 1.0} for k, L, nn, v, kind, t in entries]
    (panel_dir / "panel.json").write_text(json.dumps(panel))
    loop = "for for for for for for for for for for for for"
    replies = {"unsteered": ["The sky is blue because of scattering.", "Hi there, how are you?"],
               "L1N3+": [loop, loop], "L2N5-": ["你好你好世界", "我是谁"], "L2N9+": ["Arr matey, the sea!", "Ahoy."],
               "L3N1+": [loop, "fine thanks"]}
    (panel_dir / "bf16" / "replies.json").write_text(json.dumps(replies))
    coh = {k: [1.5, 1.5] if k != "L2N9+" and k != "unsteered" else [4.0, 4.0] for k in replies}
    (panel_dir / "bf16" / "coherence.json").write_text(json.dumps(coh))
    run = tmp_path / "loops"
    run.mkdir()
    cfg = {"panel_dir": str(panel_dir), "ngram": 4, "loop_reply": 0.5, "loop_share": 0.5, "cjk": 0.3, "broken": 2.5,
           "n_texts": 4, "prefix": 4, "length": 12, "periods": [1, 2], "skip": 1, "massive_ratio": 20.0,
           "null_share": 0.1, "n_fluent": 2, "n_null": 50, "seed": 0, "model": tiny_dir}
    (run / "config.json").write_text(json.dumps(cfg))
    common = ["--run-dir", str(run), "--model", tiny_dir, "--device", "cpu"]
    cli.main(["loops", "label,directions,geometry,causal,judge,report", *common])
    labels = json.loads((run / "labels.json").read_text())
    cls = {p["key"]: p["class"] for p in labels["pushes"]}
    assert cls == {"L1N3+": "loop", "L2N5-": "language", "L2N9+": "fluent", "L3N1+": "loop"}
    geo = json.loads((run / "geometry.json").read_text())
    assert {r["key"] for r in geo["pushes"]} == set(cls)
    assert all(0.0 <= r["rep_pct"] <= 1.0 for r in geo["pushes"])
    out = json.loads((run / "replies.json").read_text())
    for k in ("unsteered", "ablate:rep", "L1N3+", "proj:rep|L1N3+", "ablate:obs|L1N3+", "ablate:rand|L1N3+",
              "L2N9+", "proj:obs|L2N9+", "push:rep@L1", "push:obs@L3"):
        assert k in out and len(out[k]) == 2
    judge = json.loads((run / "judge.json").read_text())
    assert set(judge["coherence"]) == set(out)
    assert "pirate" in judge["trait"]["L2N9+"]
    report = (run / "REPORT.md").read_text()
    assert "## 4. Is the direction causal?" in report
    assert json.loads((run / "summary.json").read_text())["classes"]["loop"] == ["L1N3+", "L3N1+"]
