# PR 945 findings and fix plan

Sources: the completed CodeRabbit review of `2aba993`, the failed Ubuntu
public-surface check, and the Codex review of the proposed fixes.

| Finding | Evidence | Smallest fix | Root fix and decision | Validation |
|---|---|---|---|---|
| CI cannot find the merge base | The public-surface check exits 2; an isolated shallow repository reproduces it | Fetch more objects after checkout | Keep two levels of checkout history and remove the redundant one-level base fetch; use the PR base SHA | Depth 1 plus base fetch fails; depth 2 finds `730437a`; actionlint |
| Fork PRs can cancel each other or main | CodeRabbit discussion 4776524582; two forks can both name a branch `main` | Change CI's group | Use PR number or full Git ref in all workflow groups; branch/tag namespaces remain distinct | Distinct PRs, main, and a same-named tag produce distinct groups; repeated runs of one PR reuse a group |
| A dry-run tag dispatch can cancel publishing | CodeRabbit discussion 4776524605 | Disable all publication cancellation | Serialize tag publication; retain cancellation for branch build-only dispatches, as requested by the task | Tag publishing guards and cancellation expression checked together; actionlint |
| Audit reason has unescaped pipes | CodeRabbit discussion 4776524620 | Escape the two pipes | Escape the reason and check every audit-table row | Correct unescaped column counts |
| Passthrough fixture contains only positive energies | CodeRabbit nitpick on `resolution.rs`; actual grid is `[1, 1, 10, 100]` | Replace the grid | Keep the original positive-grid parity case and add a labelled non-positive case in the same test; assert exact passthrough for its first two values | The passthrough assertion fails on the old positive fixture, then passes on the non-positive case; workspace checks |

## Codex risk review

The plan has no unresolved high risk. The release condition applies to tags,
where the existing publication jobs can publish; branches keep cancellation.
PR identity prevents unrelated forks from sharing a cancellation group. Two
history levels cover both parents of the GitHub PR merge commit. The test fix
adds a case and exact assertions; it retains the original parity input and
changes no production code, tolerance, or reference data. No additional test
function is needed, so the expected Ubuntu count remains 995.

Apply and commit each fix separately. Push after the last commit. This records
the current review and CI fixes; it does not claim an additional Claude review
or request another CodeRabbit round.

## Fix validation

- `2d5831d`: depth-two checkout; isolated shallow-history regression passes.
- `13b2707`: distinct PR/full-ref concurrency groups; actionlint passes.
- `37ed493`: tag publication serializes; branch dispatch still cancels.
- `7c3f3e2`: all audit-table row column counts match their headers.
- Passthrough: the added exact assertion on the old positive grid fails with
  `[0.500007651653566, 0.500007651653566]` instead of `[0.1, 0.5]`; the labelled
  negative/zero case passes while the old positive-grid parity case remains.
- Formatting, workspace clippy, and the required default workspace tests pass
  after the test change; the complete ignored suite passed before this input
  coverage addition and will run again on Ubuntu.
- The first Ubuntu collection reports 924 definitions and 995 cases.
