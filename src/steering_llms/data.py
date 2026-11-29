from __future__ import annotations

import torch
from jaxtyping import Float, Int
from torch import Tensor
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

Conversation = list[list[str]]  # [[role, text], ...]
class ChatDataset(Dataset):
    """SFT dataset: trains only on assistant turns.

    conversations: list of message lists, i.e.
        [[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], ...]
    """
    def __init__(self, conversations: list[list[dict]], tok, max_len: int = 256,
                 verbose: bool = True):
        self.tok, self.max_len = tok, max_len
        self.items: list[dict[str, Int[Tensor, " seq"]]] = []
        dropped = 0
        for conv in conversations:
            item = self._build(conv)
            if item is None:
                dropped += 1
            else:
                self.items.append(item)
        if verbose and dropped:
            print(f"ChatDataset: kept {len(self.items)}, dropped {dropped}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Int[Tensor, " seq"]]:
        return self.items[i]

    def _build(self, conv: list[dict]):
        full = self.tok.apply_chat_template(
            conv, 
            add_generation_prompt=False,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        )
        ids = full["input_ids"][0][:self.max_len]
        labels = torch.full_like(ids, -100)
        for k, msg in enumerate(conv):
            if msg["role"] != "assistant":
                continue
            prefix = self.tok.apply_chat_template(
                conv[:k], add_generation_prompt=True, return_tensors="pt",
                return_dict=True, enable_thinking=False)["input_ids"][0]
            seg = self.tok(msg["content"], add_special_tokens=False)["input_ids"]
            start = len(prefix)
            end = min(start + len(seg), self.max_len)
            labels[start:end] = ids[start:end]
        if (labels != -100).sum() == 0:
            return None
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}

    def collate(
        self, batch: list[dict[str, Int[Tensor, " seq"]]]
    ) -> dict[str, Int[Tensor, " batch seq"]]:
        """Pad ``input_ids``/``attention_mask`` with the pad token and
        ``labels`` with ``-100``. Suitable as a ``DataLoader`` ``collate_fn``."""
        pad_id:int = (
            self.tok.pad_token_id
            if self.tok.pad_token_id is not None
            else self.tok.eos_token_id
        ) # type: ignore
        maxlen = max(b["input_ids"].size(0) for b in batch)
        ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        lbls = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        for j, b in enumerate(batch):
            n = b["input_ids"].size(0)
            ids[j, :n] = b["input_ids"]
            attn[j, :n] = b["attention_mask"]
            lbls[j, :n] = b["labels"]
        return {"input_ids": ids, "attention_mask": attn, "labels": lbls}

from dataclasses import dataclass, field
import json

@dataclass
class Correction:
    prompt: list[dict]        # session messages *before* the bad response
    chosen: list[dict]        # [{"role": "assistant", "content": "Y"}]
    rejected: list[dict]      # [{"role": "assistant", "content": "X"}]

class CorrectionLog:
    """Accumulates human corrections as preference pairs.

    Each entry is (prompt, chosen, rejected), where `prompt` is the session
    state at the moment the model generated the rejected response. Store as
    JSON; load with .load() to get a list[Correction] for PreferenceDataset.
    """
    def __init__(self, path: str | None = None):
        self.path = path
        self.entries: list[Correction] = []

    def record(self, session: list[dict], preferred: str):
        """Call after a bad generation: session ends with the rejected assistant turn."""
        rejected = session[-1]
        assert rejected["role"] == "assistant", "session must end with assistant turn"
        self.entries.append(Correction(
            prompt=session[:-1],
            chosen=[{"role": "assistant", "content": preferred}],
            rejected=[rejected],
        ))

    def save(self):
        if self.path:
            with open(self.path, "w") as f:
                json.dump([{"prompt": e.prompt, "chosen": e.chosen,
                            "rejected": e.rejected} for e in self.entries], f, indent=2)

    @classmethod
    def load(cls, path: str) -> list[Correction]:
        with open(path) as f:
            raw = json.load(f)
        return [Correction(prompt=r["prompt"], chosen=r["chosen"], rejected=r["rejected"])
                for r in raw]

class PreferenceDataset(Dataset):
    """CPO/DPO dataset: tokenizes (prompt+chosen, prompt+rejected) pairs.

    Each item returns:
        input_ids_chosen, attention_mask_chosen, labels_chosen
        input_ids_rejected, attention_mask_rejected, labels_rejected
    The prompt tokens are masked (-100) in both; only the response differs.
    """
    def __init__(self, corrections: list[Correction], tok, max_len: int = 512):
        self.tok, self.max_len = tok, max_len
        self.items = [self._build(c) for c in corrections]
        self.items = [i for i in self.items if i is not None]  # drop truncated-away responses

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

    def _tokenize_pair(self, prompt: list[dict], response: list[dict]):
        """Returns (ids, labels) where labels is -100 over the prompt."""
        conv = prompt + response
        full = self.tok.apply_chat_template(
            conv, add_generation_prompt=False, return_tensors="pt",
            return_dict=True, enable_thinking=False)
        ids = full["input_ids"][0][:self.max_len]
        labels = torch.full_like(ids, -100)
        # response starts after the prompt's generation-prompt render
        prefix = self.tok.apply_chat_template(
            prompt, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, enable_thinking=False)["input_ids"][0]
        seg = self.tok(response[0]["content"], add_special_tokens=False)["input_ids"]
        start = len(prefix)
        end = min(start + len(seg), self.max_len)
        if start >= self.max_len:
            return None  # prompt already exceeds max_len; nothing to train on
        labels[start:end] = ids[start:end]
        return ids, labels

    def _build(self, c: Correction):
        chosen = self._tokenize_pair(c.prompt, c.chosen)
        rejected = self._tokenize_pair(c.prompt, c.rejected)
        if chosen is None or rejected is None:
            return None
        return {"chosen": chosen, "rejected": rejected}

    def collate(self, batch):
        """Pad chosen and rejected separately; return six tensors."""
        out = {}
        for side in ("chosen", "rejected"):
            ids_list = [b[side][0] for b in batch]
            lbl_list = [b[side][1] for b in batch]
            maxlen = max(x.size(0) for x in ids_list)
            pad = self.tok.pad_token_id or self.tok.eos_token_id
            ids = torch.full((len(batch), maxlen), pad, dtype=torch.long)
            attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
            lbls = torch.full((len(batch), maxlen), -100, dtype=torch.long)
            for j, (i, l) in enumerate(zip(ids_list, lbl_list)):
                n = i.size(0)
                ids[j, :n] = i; attn[j, :n] = 1; lbls[j, :n] = l
            out[f"{side}_input_ids"] = ids
            out[f"{side}_attention_mask"] = attn
            out[f"{side}_labels"] = lbls
        return out