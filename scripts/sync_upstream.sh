#!/usr/bin/env bash
# Merge ramayer's upstream (remote `origin`) into our fork's main (remote `fork`) on a branch.
#
#   scripts/sync_upstream.sh            # report, and if upstream has new commits, merge them on a branch
#   scripts/sync_upstream.sh --check    # report only
#
# It never pushes. When there is something to merge it:
#   1. creates sync-upstream-YYYYMMDD from fork/main and merges origin/main with a merge commit;
#   2. stops on conflicts, listing them;
#   3. lists the notebooks, tests and library files upstream changed;
#   4. runs the quick test suite.
# The rest (running changed notebooks, pushing to fork, the fork PR) is in
# .claude/skills/sync-upstream/SKILL.md.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

UPSTREAM=${UPSTREAM:-origin/main}   # overridable, e.g. for a dry run
BASE=${BASE:-fork/main}

git fetch -q origin
git fetch -q fork
read -r behind ahead < <(git rev-list --left-right --count "$UPSTREAM...$BASE")
echo "upstream ($UPSTREAM $(git rev-parse --short $UPSTREAM)) has $behind commit(s) we lack;"
echo "we ($BASE $(git rev-parse --short $BASE)) have $ahead commit(s) upstream lacks."

if [[ "$behind" == 0 ]]; then
  echo "Up to date: nothing to merge."
  exit 0
fi

echo
echo "New upstream commits:"
git log --oneline --no-merges "$BASE..$UPSTREAM"
echo
echo "Files upstream changed since our last merge base:"
git diff --stat "$(git merge-base $BASE $UPSTREAM)" "$UPSTREAM" | tail -n 40
CHANGED_NB=$(git diff --name-only --diff-filter=AM "$(git merge-base $BASE $UPSTREAM)" "$UPSTREAM" -- '*.ipynb')
echo
echo "Notebooks added or changed upstream (run these on MPS, see the skill):"
echo "${CHANGED_NB:-  (none)}"

[[ "${1:-}" == "--check" ]] && exit 0

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "Working tree has uncommitted changes to tracked files; commit or stash them first." >&2
  exit 1
fi

BRANCH="sync-upstream-$(date +%Y%m%d)"
git checkout -b "$BRANCH" "$BASE"
if ! git merge --no-ff --no-edit -m "Merge ramayer/steering-qwen main into our main" "$UPSTREAM"; then
  echo
  echo "CONFLICTS on $BRANCH (resolve, keeping our fixes; then 'git commit'):"
  git diff --name-only --diff-filter=U
  exit 2
fi

echo
echo "Merged on $BRANCH. Running the quick suite..."
HF_HUB_OFFLINE=1 uv run pytest -m "not slow" -q
