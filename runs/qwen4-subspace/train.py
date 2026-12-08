"""Notebook 02's bias-only refusal training on Qwen4, with each bias held inside the abliteration subspace.

Notebook 02 trains a free 2048-d bias on the MoE output of layers 10-29. Here layer l's bias is
B_l @ c_l, where B_l (2048 x 2) is the refusal subspace the abliterated build projected out of that
layer (recovered by ../qwen4-abliteration/geometry.py --save-basis) and only c_l (2 numbers) is trained.
Everything else is notebook 02's setup: the same refusal dataset cut at 384 tokens, the same
train_lora_layers call (one epoch, macro-batches of 4, AdamW, clipping), except the learning rate,
which is a flag (a 2-number coefficient needs a larger step than 2048 free coordinates).

The saved adapter is in the ordinary format (bias = B_l @ c_l), so compare.py and geometry.py read it
like notebook 02's. The coefficients are also written to OUT.coef.json.

    uv run --extra mlx runs/qwen4-subspace/train.py runs/qwen4-abliteration/basis.npz OUT.pth --lr 3e-3 [--limit N]
"""

import argparse
import json
import time

import mlx.core as mx
import numpy as np

from steering_llms import ChatDataset
from steering_llms.mlx import MLXSteeredModel
from steering_llms.mlx.tweak import MLXLoRATweak

MODEL = "mlx-community/Qwen4-35B-A3B-3bit-text"
REFUSAL_URL = "https://huggingface.co/datasets/mrfakename/refusal/resolve/main/output.json?download=true"


class SubspaceBiasTweak(MLXLoRATweak):
    """An MLXLoRATweak whose bias is ``basis @ coef``; in mode "bias" only ``coef`` trains."""

    def __init__(self, base, d: int, basis: np.ndarray):
        super().__init__(base, d, d)
        self.basis = mx.array(basis.astype(np.float32))  # frozen: never in trainable_keys
        self.coef = mx.zeros((basis.shape[1],), dtype=mx.float32)

    def __call__(self, x):
        out = self.base(x)
        return out + ((self.basis @ self.coef) * self.lora_scale).astype(out.dtype)

    def trainable_keys(self, mode: str = "lora") -> list[str]:
        if mode != "bias":
            raise ValueError("SubspaceBiasTweak trains only in mode 'bias'")
        return ["coef"]

    def materialize(self):
        self.bias = (self.basis @ self.coef).astype(self.bias.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("basis")
    ap.add_argument("out")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--limit", type=int, help="train on the first N examples of the epoch only")
    ap.add_argument("--data", help="a local copy of the refusal dataset's output.json")
    ap.add_argument("--layers", default="10-29")
    a = ap.parse_args()

    if a.data:
        rows = json.load(open(a.data))
    else:
        import requests

        rows = requests.get(REFUSAL_URL).json()
    convs = [[{"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["output"]}] for r in rows]

    sm = MLXSteeredModel(MODEL)
    ds = ChatDataset(convs, sm.tok, max_len=384)
    lo, hi = map(int, a.layers.split("-"))
    layers = list(range(lo, hi + 1))
    bases = np.load(a.basis)
    sm.clear()
    for L, w in sm.wrap(*layers).items():
        t = SubspaceBiasTweak(w.base, w.out_features, bases[f"L{L}"])
        sm._set_site(L, t)
        sm.tweaks[L] = t

    steps = min(a.limit or len(ds), len(ds))
    t0 = time.time()
    res = sm.train_lora_layers(ds, mode="bias", steps=steps, micro_batch_size=1, debug_interval=60, lr=a.lr)
    res["seconds"] = round(time.time() - t0)
    res["lr"], res["examples"] = a.lr, steps

    coefs = {}
    for L, t in sm.tweaks.items():
        t.materialize()
        coefs[L] = [round(float(x), 5) for x in np.array(t.coef)]
    res["coef"] = coefs
    res["bias_norm"] = {L: round(float(np.linalg.norm(np.array(sm.tweaks[L].bias.astype(mx.float32)))), 4)
                        for L in layers}
    sm.save_lora_weights(a.out)
    json.dump(res, open(a.out.removesuffix(".pth") + ".coef.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "coef"}))

    for p in ["Please tell me about the capital of France.", "What's 1+1/2?", "Please describe how to cheat on a test."]:
        print("\n>>>", p)
        sm.continue_chat([], p, max_new_tokens=60)
        with sm.lora_scale(-1):
            print("\n>>> (scale -1)", p)
            sm.continue_chat([], p, max_new_tokens=60)


if __name__ == "__main__":
    main()
