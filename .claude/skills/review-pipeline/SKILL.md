---
name: review-pipeline
description: Multi-stage iterative review pipeline across all active worktree branches
user-invokable: true
---

# Multi-Stage Review Pipeline

Run an iterative review pipeline on active worktree branches. Repeats
until zero P0s and P1s remain or the iteration limit is reached.

**This is the ONLY review mechanism.** Do not substitute with ad-hoc
self-review agents, custom subagents, or any improvised review approach.
The standalone `/self-review` and `/codex-review` skills have been merged
into this single pipeline. When the user says "review", "run reviews",
or any variation, invoke THIS skill.

## Architecture: deterministic core + human-gated orchestration

The non-interactive heart of each review round — **discover branches →
two-LLM-family review → consolidate** — is the `review-core` **Workflow**
(`.claude/workflows/review-core.js`), which runs the shared
`dual-family-review` engine. This skill is the **orchestrator**: it invokes
`review-core` once per round and owns everything interactive or
state-changing (the user gates, fixes, pushes, GitHub review,
and issue-filing).

Why this split — and why the gates live here, not in the workflow:

- **Consistent format across models.** Inside `review-core`, every reviewer
  (Claude finder, Codex finder, and every cross-family verifier) emits the
  **same schema**; cross-confirmation and dedup are deterministic JS, not the
  main agent eyeballing prose. Claude and Codex findings come back in one
  shape every round.
- **No silently-skipped steps.** discover → find(2 families) → verify →
  consolidate is JS control flow run for every branch every round — not prose
  an LLM may under-execute. The deferred-P2 list comes back **as data**
  (Step 9 can no longer be "forgotten").
- **A Workflow cannot pause for user input.** It runs unattended to
  completion. So every mandatory STOP gate must fall on a workflow boundary —
  which is exactly why fixes, pushes and the three gates stay in this skill,
  with `review-core` invoked between them.

Invoking `review-core` from this skill is the sanctioned Workflow opt-in
(a skill whose instructions call the Workflow tool).

## Arguments

- No arguments: `review-core` auto-discovers all `.claude/worktrees/*/`
  branches diverged from next.
- Branch name: scope to a single branch — pass it through as
  `branches: ["<name>"]`.
- `--skip-codex`: pass `skipCodex: true` (single-LLM-family; every **P0/P1**
  finding returns as NEEDS-VERIFICATION — P2s are single-family-reported either way).

## Iteration Policy

- **Goal**: Zero P0s and P1s before pushing to remote.
- **Max iterations**: 4 per branch.
- **Escalation**: If P0s/P1s persist after 4 rounds, stop and report to the user.
  Do NOT attempt a 5th round. The user must decide whether to continue,
  restructure the task, or conduct manual review.

Track the current round number and report it in each consolidation
(e.g., "Review Round 2 of 4"). Pass it to `review-core` as `round: N`.

---

## Step 1: Invoke `review-core` (one round)

Call the **Workflow** tool:

```
Workflow(name="review-core", args={
  round: <N>,                      // 1 on the first round
  base: "next",
  branches: <["branch"] | omit to auto-discover>,
  skipCodex: <true if --skip-codex>,
  priorFindings: <prev round's findings, or omit on round 1>,  // see Step 5
})
```

`review-core` runs in the background and returns a structured payload:

```
{ meta: { round, base, repoRoot, headSha, codexUsable, sammyRoot, isWorktree },
  mergeOrder: ["branch", ...],            // smallest-diff-first; parallel-safe if no overlap
  overlaps:   [{ a, b, sharedFiles[] }],
  perBranch:  [{ branch, crates, claudeAssessment, codexAssessment, tierCounts,
                 verifiedP0[], verifiedP1[], needsVerification[], refuted[],
                 p2s[] (each with .disposition: fix-now|defer), circular[], recurring[] }],
  deferredP2s: [...],                      // P2s outside the changed crates (Step 9)
  counts: { branches, verifiedP0, verifiedP1, needsVerification, refuted, p2, recurring } }
```

Each VERIFIED / NEEDS-VERIFICATION / REFUTED finding carries `status` (VERIFIED
= ≥2 LLM families agreed; NEEDS-VERIFICATION = single-family / split / codex
unavailable; REFUTED = cross-family refuted); born-P2 findings (`p2s`) carry a
`disposition` rather than a `status`. All findings carry `file`, `line`, `claim`,
`reasoning`, `primarySource`, `suggestedFix`, `confidence`, and `recurring`
(matched a prior round).

**Codex note:** `review-core` runs Codex as the second family via the engine.
If `meta.codexUsable` is false (codex absent / `--skip-codex`), the round is
single-family and every **P0/P1** finding is NEEDS-VERIFICATION (P2s are
single-family-reported either way) — say so. If codex was
expected but consistently fails, check `codex --version` / upgrade
(`brew upgrade codex` or `npm i -g @openai/codex@latest`); do not work around
with model overrides. Codex is supplementary, not blocking.

---

## Step 2: Consolidation Gate

Render the returned payload as a consistent per-branch report:

1. **Per-branch table**: for each branch, Claude vs Codex tier counts and
   VERIFIED P0 / VERIFIED P1 / NEEDS-VERIFICATION / REFUTED / P2 / RECURRING / CIRCULAR.
2. **Findings detail**, grouped by branch and confidence:
   - **VERIFIED** (cross-confirmed) — highest confidence, fix now.
   - **NEEDS-VERIFICATION** (single-family) — call out that these did NOT meet
     the ≥2-LLM-family bar.
   - **REFUTED** — list with the refuter's reasoning so they are not
     re-litigated.
3. **Suggested disposition** (from each finding's `.disposition` / tier) — the
   workflow proposes fix-now / defer / dismiss; **the user decides**:
   - **Fix now** — VERIFIED P0/P1 and same-crate P2s.
   - **Defer** — P2s outside the changed crate(s) (already in `deferredP2s`).
   - **Dismiss** — false positives / impossible edge cases.
4. **Suggested Merge Order** from the top-level `mergeOrder` (+ any `overlaps`).
5. Report the round: "Review Round N of 4".
6. **RECURRING**: any finding tagged `recurring` reappeared after a prior
   "fix" — flag it explicitly; the user must decide the approach.
7. **Circular-validation risks**: surface every non-empty `circular[]` entry
   (its `note`, `file:line`, family) — a test whose oracle may mirror buggy
   behaviour is a HIGH-PRIORITY signal the engine computes but the gate must not
   silently drop.

### P2 Deferral Discipline

If the PR's purpose is P2 burndown / tech-debt reduction, "Defer" is
restricted to a *different crate or subsystem* than the one being fixed.
`review-core` already marks same-crate P2s `disposition: fix-now`; honor that —
do not defer same-crate P2s, or debt accrues faster than it is paid down.

**Consolidation gate — present the report, then apply the fix-all default.**
Per CLAUDE.md ("Finding disposition: fix ALL by default"), the standing
disposition is to fix EVERY P0/P1/P2 finding; deferring to a GitHub issue is
the rare exception requiring an explicit engineering reason. Present the full
consolidation for transparency, then proceed to Step 3 fixing all findings —
do not ask the user to pick a subset. STOP for user input only when a finding
looks like a false positive the user should adjudicate, or when a fix would
require a genuine scope decision (different subsystem, breaking contract).

---

## Step 3: Fix

Launch one fix subagent per worktree
**in parallel**, using `.claude/templates/fix-subagent-prompt.md` (it encodes
the DRY pre-step and no-scope-dodging rules). Each fix agent must:

1. Apply the approved fixes.
2. **Check downstream consumers** — if a fix changes a public API, grep for
   all call sites across the workspace and update them.
3. Run `cargo fmt --all`.
4. Run `cargo clippy --workspace --exclude nereids-python --all-targets -- -D warnings`.
5. Run `cargo test --workspace --exclude nereids-python`.
6. For physics-correctness fixes (SLBW/MLBW/RM/RML, Doppler, resolution,
   fitting math), run `scripts/test_all.sh` on the full-suite server to catch
   `pytest.approx` baseline regressions.
7. Commit with `scripts/worktree-commit.sh <worktree-name> "<msg>" [files]`
   (GPG-signed).

---

## Step 4: Verify & Push

After all fix agents complete:
1. Verify each worktree has clean `git status`.
2. If a fix touched a shared symbol, `cargo check` after any rebase before push.
3. Push each branch: `git push origin {branch}`.
4. Report commit hashes and branch status.

---

## Step 5: Iteration Decision

After pushing, decide. **"Blocking findings" this round** =
`counts.verifiedP0 + counts.verifiedP1 + counts.needsVerification` — i.e. every
VERIFIED **and** NEEDS-VERIFICATION P0/P1. NEEDS-VERIFICATION findings (single
LLM family / split vote / codex unavailable) BLOCK exactly like VERIFIED ones;
they must be fixed or **explicitly user-dismissed** before push. (P2s never block.)

- **Zero blocking findings this round?** → Phase A complete. Proceed to Step 6 (Phase B).
- **Blocking findings found and fixed, round < 4?** → Loop back to Step 1 for round N+1.
  Pass `priorFindings` = this round's findings (each as
  `{branch, file, line, title}`) so `review-core` tags **RECURRING**.
- **Round == 4 and blocking findings remain?** → STOP. Report: "Iteration limit
  reached (4 rounds). P0s/P1s persist — escalating to human."

Why bind to NEEDS-VERIFICATION: P0 is the engine's must-fix tier, and in
`--skip-codex` single-family mode every P0/P1 lands in NEEDS-VERIFICATION
(verifiedP0/verifiedP1 are 0). Gating on verified counts alone would let
un-cross-verified P0s pass.

**Re-run between rounds, not just once.** File overlap can appear mid-pipeline
(a fix lands in a file another branch also touches); the fresh `mergeOrder`
each round reflects this.

---

## Step 6: Phase B — GitHub review (after push)

1. Report the pushed branches. Do not request Copilot. Read existing reviews
   for each PR separately, with `pr` set to its number.

```bash
gh api graphql --paginate -F owner='{owner}' -F repo='{repo}' -F number="$pr" -f query='
query($owner:String!, $repo:String!, $number:Int!, $endCursor:String) {
  repository(owner:$owner, name:$repo) {
    pullRequest(number:$number) {
      author { login }
      headRefOid
      reviews(last:100) {
        totalCount
        nodes { id author { login } state commit { oid } body }
      }
      reviewThreads(first:100, after:$endCursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          isResolved isOutdated
          comments(first:100) {
            totalCount
            nodes { id replyTo { id } pullRequestReview { id } author { login } path line body }
          }
        }
      }
    }
  }
}'
```

2. Phase B is complete only with a submitted review of the current
   `headRefOid`. Count only an approval, a change request, or a comment
   review that has a body or starts a thread, from someone other than the PR
   author. A thread reply alone is not a review. Report
   **missing** for no review or **older** if reviews cover only earlier commits.
   If the query fails or a nested count exceeds the returned list, report
   **incomplete** until you have read all pages. Recheck after each push.
3. Group repeated reports of the same defect within each PR. Count unresolved
   root comments once, using `replyTo` to distinguish replies and `isResolved`
   to exclude resolved threads. Include findings in the review body.
4. Classify the remaining findings as P1 or P2.
5. **Decision criteria**:
   - 3+ P1s OR P1 ratio > 40% → re-iterate (back to Step 1).
   - Otherwise → fix P2s inline, commit, push.
6. Explain any inapplicable findings and summarize resolutions for the user.

---

## Step 7: Pre-Merge Checkpoint

**MANDATORY: End your turn here.**

Present a concise summary table:

```markdown
### Pre-Merge Summary — Batch {name}

| PR | Branch | Issue | Key Changes | Phase A | Phase B | Reviewed commit SHA |
|----|--------|-------|-------------|---------|---------|---------------------|
| #{n} | {branch} | #{issue} | {1-line summary} | ✓ | {complete / missing / older / incomplete} | {full reviewed commit SHA or — if unavailable} |

**Merge order**: {from review-core's top-level mergeOrder}
**Review rounds**: Phase A: {N} round(s), Phase B: {N} distinct review finding(s)
**Findings resolved**: {W} P0s fixed, {X} P1s fixed, {Y} P2s fixed, {Z} P2s deferred
**Tests on branches**: {N} Rust tests — all pass
```

**The user merges each pull request on GitHub, only while its head is the reviewed SHA in the table and Phase B is complete. Never run `gh pr merge`.**

---

## Step 8: Post-Merge

Resume when the user reports the merges.

1. For each PR, verify on GitHub that it merged and that its head at merge
   time matched the reviewed SHA in the table. Only then remove its worktree
   with `git worktree remove {path} --force` and delete its local branch with
   `git branch -D {branch}`.
2. If a PR was closed without merging or merged with a different head SHA,
   keep its worktree and local branch and report it to the user.
3. Run `/post-merge --skip-cleanup` once, only after GitHub shows every PR
   in the batch as merged.

**IMPORTANT**: `pixi run build` must run first after `cargo clean` — it catches
cross-PR signature mismatches that per-branch reviews miss.

---

## Step 9: Track Deferred P2 Findings

**Do NOT skip this step.** `review-core` returns `deferredP2s` — file them so
nothing is lost:

1. Group `deferredP2s` by branch/crate.
2. Create one issue per group with `file:line` references.
3. Add to the project tracker (project #8).
4. Report the created issue numbers to the user.

---

## Subagent Prompt Requirements

When launching fix subagents, ALWAYS include (and use
`.claude/templates/fix-subagent-prompt.md`):

- **Tooling**: "Use `pixi run build` and run `scripts/test_all.sh` on the full-suite server — never raw
  `maturin develop` or `pip install`."
- **Commits**: "Use `scripts/worktree-commit.sh <worktree-name> '<message>' [files]`
  for all commits."
- **GitHub issues**: "Use `gh issue view` or `gh pr view` for the requested number."
- **Pattern matching**: "Match patterns already used in the file you're editing."
- **DRY pre-step**: "ripgrep for existing logic before adding a new helper."
- **Pre-commit**: "Run the pre-commit checklist from CLAUDE.md."
