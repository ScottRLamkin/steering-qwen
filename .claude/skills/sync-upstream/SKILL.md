---
name: sync-upstream
description: Merge ramayer/steering-qwen (remote `origin`) into our fork's main (remote `fork`), check that any notebooks upstream added or changed run on MPS as well as CUDA, and land it through a fork PR. Use when asked to sync, merge or catch up with upstream / ramayer.
---

# Sync with upstream

Our fork (`fork` = ScottRLamkin/steering-qwen) carries work upstream (`origin` = ramayer/steering-qwen) lacks, so a sync is always a **merge into fork main**, never a reset or fast-forward of ours onto theirs.

## Rules

- **Pushing:** push only to `fork`; never `git push origin`.
- **Upstream PRs:** never open one unless the user asks in words.
- **Merge style:** merge commits only (`--no-ff`, and `gh pr merge --merge`), never squash or rebase.
- **What not to commit:** the untracked `docs/`, `reports/` and `research_notes/`, and `notebooks/*.pth` or `notebooks/tmp/`.
- **End commit messages with** `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Steps

1. **Check:** `scripts/sync_upstream.sh --check`.
   - It reports how many commits each side lacks, upstream's new commits, the files upstream changed, and the notebooks upstream added or changed.
   - If upstream has 0 new commits, report "up to date" and stop.
2. **Merge:** `scripts/sync_upstream.sh`.
   - It creates `sync-upstream-YYYYMMDD` from `fork/main` and merges `origin/main`.
   - On conflicts it stops and lists them (exit code 2). Resolve them **keeping our fixes and taking their new features**: read both sides; don't pick one wholesale.
   - Fork-only work that must survive a merge:
     - the calibration hooks (`SteeredModel._layer_norms`, the `_calib_chat` facade);
     - `release_allocator_cache` in the trainers;
     - `HF_DEACTIVATE_ASYNC_LOAD` in `load_model`;
     - `Steerer.layers_path`;
     - the quick and slow test markers;
     - the `neurons` package;
     - `runs/`.
   - After resolving, `git commit`, then rerun `HF_HUB_OFFLINE=1 uv run pytest -m "not slow" -q`.
   - If `uv.lock` conflicts, take theirs and run `uv lock`; don't hand-merge it.
3. **Cross-platform notebook check**, for every notebook step 1 listed:
   - `caffeinate -i uv run scripts/run_notebooks.py <notebooks...> --out runs/notebooks` runs each headless on MPS at its own settings, in its own directory.
   - **Fix MPS-only breakage behind device guards,** e.g. `if torch.cuda.is_available(): <original> else: <MPS/CPU path>`, and keep the CUDA path byte-identical to upstream's.
   - Usual causes:
     - hard-coded `device_map="auto"`/NF4/`cuda`;
     - missing local data files;
     - renamed `assets/`;
     - MPS memory.
   - Long training cells are fine; use `--sub 'old=>new'` only for a first smoke run, then run at full settings.
   - **CUDA** is checked by the user on Colab (`colab/cuda_check.ipynb`). Say so in the report; don't claim it.
   - Update the timing table in `README.md` (Notebooks) and `runs/notebooks/NOTES.md`.
4. **Full suite:** `HF_HUB_OFFLINE=1 uv run pytest -q` (about 4.5 min).
5. **Land it:**
   - `git push -u fork <branch>`;
   - `gh pr create --repo ScottRLamkin/steering-qwen --base main --head <branch>`, with a body listing the upstream commits, the conflicts and how each was resolved, the notebook results table, and test counts. End the body with "🤖 Generated with [Claude Code](https://claude.com/claude-code)";
   - `gh pr merge <n> --repo ScottRLamkin/steering-qwen --merge`. Merging to fork main is pre-approved once tests pass.
6. **Report:** what upstream added, the conflicts and their resolutions, which notebooks ran (with time and errors), what wasn't checked (CUDA), and the PR link.
