# Release Pipeline

Cut a new NEREIDS release. The work is mostly bumping workspace versions,
tagging, and pushing — the actual building / publishing / homebrew update
happens on CI when the tag arrives. This skill is the wrapper that gets
the bumps right and verifies CI succeeded.

## Arguments

- Default to 0.4.0, already in the manifests. Supply another stable
  version without the leading `v` only when preparing that release.
- `--skip-bump` skips only the version edits. Always check both dates.
- `--dry-run` builds artifacts from `next` and stops before promotion.

## Pre-flight gates (Step 1)

1. For `--dry-run`, run `gh workflow run publish.yml --ref next -f dry_run=true`,
   check the builds and stop here. Leave branches and tags untouched.
2. Start release preparation on a clean feature branch from `origin/next`.
   All feature and version-bump PRs target `next`.
3. Choose the stable package version and an unused candidate tag. Check tag
   names locally and on origin before tagging.

## Step 2: Bump versions

Unless using `--skip-bump`, run `pixi run bump-version <NEW>` for a new
version. At 0.4.0 the script exits without rolling the notes or dating the
citation. Set both dates and the comparison links by hand during
[release preparation](../../../docs/guide/src/releases.md#prepare-the-release).
In every case, verify the changelog heading and `CITATION.cff` date-released
against the intended release date before accepting a candidate.

Check these files from the workspace root.

- `Cargo.toml` sets the workspace package version and eight versioned internal dependencies. The unpublished `nereids-testref` dependency uses only a path.
- `pyproject.toml` sets the Python package version and pins the `gui` extra to `nereids-gui==<NEW>`.
- `apps/gui/pyproject.toml` sets the GUI wheel version.
- `README.md` uses the workspace version in the Rust installation command.
- `CITATION.cff` supplies the version and date for both packages through the GUI symlink.
- `CHANGELOG.md` holds the 0.4.0 notes under `[0.4.0] - Unreleased` until release preparation.

Preserve fixture versions and historical references. Update the Homebrew
template version and checksum together after verifying the stable DMG digest.
See [Refresh the cask template](../../../docs/guide/src/releases.md#refresh-the-cask-template).

## Step 3: Verify Cargo.lock

```sh
cargo check --workspace --locked -j 2
```

All eleven workspace packages inherit the workspace version. Check that
the lockfile diff changes only their versions.

## Step 4: Pre-commit checklist (mandatory)

```
cargo fmt --all
scripts/check.sh
cargo clippy --workspace --exclude nereids-python --all-targets -j 2 -- -D warnings
cargo test --workspace --exclude nereids-python -j 2
scripts/test_all.sh  # On the full-suite server
```

Run the local checks before each commit. All checks must pass before
tagging. Record open comparisons separately from required test results.

## Step 5: Push the release preparation branch

```sh
git add Cargo.toml Cargo.lock README.md pyproject.toml apps/gui/pyproject.toml CITATION.cff CHANGELOG.md
git commit -S -m "Prepare v<NEW>"
```

Push the feature branch and wait for the user to merge its reviewed PR into `next` on GitHub.

## Step 6: Promote and tag

Follow the [release commands](../../../docs/guide/src/releases.md). Require
the post-merge checks, server tests and successful push CI on the exact
`next` commit. Hold `next` there through acceptance.

For the one-time 0.4.0 transition, stop for the owner. The owner backs up
and verifies the old `main` outside `v*`, creates `qa` at the tested commit
and starts `main` there only after that untagged candidate is accepted.
Thereafter both branches advance only by fast-forward.

Before **each** candidate or stable tag, fetch and require
`git merge-base --is-ancestor origin/main "$candidate"` to succeed.
Promote to `qa` with a lightweight candidate tag. Check both dates on
that commit even with `--skip-bump`. For corrections return to `next`,
retest and cut another candidate. Publish only the actual accepted tag's
commit, still at both `next` and `qa`, by advancing `main` with a lightweight
stable tag. Documentation goes live when `main` advances.

Use `vX.Y.Z` for stable releases. Candidate tags append `rcN`, `alphaN` or
`betaN` with an optional hyphen before the label and dot before the number.
The numeric version must match the Cargo workspace and both Python manifests.

## Step 7: Monitor the pipeline

Set `TAG` to the candidate or stable tag and select its run:

```
gh run watch $(gh run list --workflow=publish.yml --branch "$TAG" --limit 1 --json databaseId --jq '.[0].databaseId')
```

Or check status without blocking:

```
gh run list --workflow=publish.yml --limit 3
```

The `release-tag` job validates the tag and package versions. Candidate tags
run CI and the four artifact builds, and attach the artifacts to a GitHub
prerelease. Stable tags enable all publication jobs in the
[workflow](../../../.github/workflows/publish.yml).

1. `build-wheels` — Python library wheels for Linux x86_64, macOS arm64,
   Windows. Windows is `continue-on-error: true` (HDF5 static-link can
   fail there); a Windows failure is *not* a blocker.
2. `build-sdist` — source distribution.
3. `build-gui` — GUI wheels for Linux + macOS.
4. `build-macos-app` — macOS `.app` bundle + DMG via `cargo bundle`.
5. `publish-pypi` — uploads `nereids` to PyPI (env: `pypi`).
6. `publish-gui-pypi` — uploads `nereids-gui` to PyPI (env: `pypi-gui`).
7. `publish-crates` — publishes `endf-mat`, `nereids-core`, `nereids-endf`,
   `nereids-physics`, `nereids-io`, `nereids-counts`, `nereids-transmission`,
   then `nereids-analysis`.
   `nereids-testref` is development-only. The Python binding and GUI ship as wheels.
8. `github-release` — creates the GitHub Release with all artifacts and
   `generate_release_notes: true` (auto-fills from merged PRs since the
   previous tag).
9. `update-homebrew` — bumps version + sha256 in the tap repo's
   `Casks/nereids.rb`. Skipped for prereleases (`rc`/`alpha`/`beta`).

## Step 8: Verify artifacts landed

For a stable release, run all four checks and report any failures.

```
# PyPI library
curl -sf "https://pypi.org/pypi/nereids/<NEW>/json" >/dev/null && echo OK || echo MISSING

# PyPI GUI
curl -sf "https://pypi.org/pypi/nereids-gui/<NEW>/json" >/dev/null && echo OK || echo MISSING

# crates.io (sample one — others publish in dep order)
curl -sf "https://crates.io/api/v1/crates/nereids-core/<NEW>" >/dev/null && echo OK || echo MISSING

# GitHub Release
gh release view v<NEW> >/dev/null 2>&1 && echo OK || echo MISSING
```

## Step 9: Stable release housekeeping

1. **Visual check** of the GitHub Release page — confirm the auto-generated
   notes captured the expected PRs and the release-asset list contains
   wheels (Linux+macOS+Win), sdist, GUI wheels (Linux+macOS), and the
   macOS DMG.
2. **Homebrew tap** — visit `https://github.com/ornlneutronimaging/homebrew-nereids`
   and confirm the latest commit there bumped `Casks/nereids.rb`. (The
   workflow's `update-homebrew` job needs `HOMEBREW_TAP_TOKEN`; if absent
   it errors and the tap will be stale.)
3. **Memory**: only update memory if the *release process itself* surfaced
   a non-obvious lesson (e.g. a new file location to bump, a CI flake
   pattern). Routine release outcomes are not memory-worthy.

## Step 10: Report

Present a concise summary table to the user:

```markdown
### Release v<NEW> — published

| Artifact | Status | URL |
|----------|--------|-----|
| GitHub Release | ✓ | https://github.com/ornlneutronimaging/NEREIDS/releases/tag/v<NEW> |
| PyPI nereids | ✓ | https://pypi.org/project/nereids/<NEW>/ |
| PyPI nereids-gui | ✓ | https://pypi.org/project/nereids-gui/<NEW>/ |
| crates.io | ✓ | https://crates.io/crates/nereids-core/<NEW> |
| Homebrew tap | ✓ | https://github.com/ornlneutronimaging/homebrew-nereids |

Pipeline: [run #N](https://github.com/ornlneutronimaging/NEREIDS/actions/runs/<id>)
Release notes auto-generated from PRs since v<PREV>.
```

If a Windows wheel build failed (`continue-on-error: true`), note it
explicitly so the user can decide whether to investigate or accept.

## Failure modes & remediation

- **Tag already exists.** Verify its target. Use the next RC number for a
  revised candidate and a new stable version for a new release.
- **Partial publication.** Check which files and crate versions reached each
  registry. Set `RUN_ID` to the original run ID. Retry failed jobs with `gh run rerun "$RUN_ID" --failed` on the
  original tag. The library wheel job skips existing files. The GUI wheel
  job does not. Use a new patch version for replacement artifacts.
- **macOS DMG download timeout in `update-homebrew`.** The job retries
  for 5 minutes; if all 30 attempts fail, the GitHub Release exists but
  Homebrew is stale. Manual fix: clone the tap, edit Casks/nereids.rb
  with the new version + sha256, push.
- **Pipeline doesn't start after tag push.** Verify the tag matches
  `v*` (not just any tag) and check the Actions tab. If the workflow is
  disabled, re-enable it.
