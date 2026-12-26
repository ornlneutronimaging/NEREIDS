# Release Pipeline

Cut a new NEREIDS release. The work is mostly bumping versions across the
workspace, rolling the changelog, tagging, and pushing — the actual building /
publishing / homebrew update happens on CI when the tag arrives. This skill is
the wrapper that gets the bumps right and verifies CI succeeded.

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
- Write `.github/release-notes/<tag>.md` for each candidate. Stable tags use
  that file if present or the matching changelog section. Check the final
  text with `python3 scripts/release_notes.py "$TAG"` before tagging.
  Zenodo archives it at publication.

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
cargo check --workspace --exclude nereids-python --examples -j 2
scripts/test_all.sh  # On the full-suite server
```

Run the local checks before each commit. All checks must pass before
tagging. Record open comparisons separately from required test results.

## Step 4a: Docs build + extras smoke test (mandatory)

```
pixi run doc-build
```

`doc-build` chains `doc-guide` (mdBook), `doc-api` (rustdoc), and
`doc-python` (pdoc on the installed wheel). Visually scan:

- `target/book/index.html` — landing page
- `target/book/api/` — rustdoc renders without missing items
- `target/book/python/nereids.html` documents `load_endf`
- `target/book/python/nereids/analysis.html` documents `fit`, `map`, `calibrate` and `predict_bins`
- The curated `python-api.md` page reflects any new `__init__.pyi` surface

On a supported GUI platform, build both wheels from the same commit.
Use a fresh virtual environment so the GUI extra resolves to the local
wheel before publication.

```sh
scratch=$(mktemp -d)
python -m venv "$scratch/venv"
pixi run -- maturin build --release -j 2 -i "$scratch/venv/bin/python" \
  --manifest-path bindings/python/Cargo.toml --out "$scratch"
pixi run -- maturin build --release -j 2 \
  --manifest-path apps/gui/Cargo.toml --out "$scratch"
wheel=$(find "$scratch" -maxdepth 1 -name 'nereids-*.whl')
"$scratch/venv/bin/python" -m pip install "$wheel"
"$scratch/venv/bin/python" -m pip install --find-links "$scratch" "${wheel}[gui,mcp]"
"$scratch/venv/bin/python" -c "from nereids.analysis import fit, map, calibrate, predict_bins"
```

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

Create or fast-forward `qa` to `next` and push a lightweight candidate tag.
Leave `main` unchanged. Check both dates even with `--skip-bump`. For
corrections return to `next`, retest and cut another candidate.

Once QA accepts the tag, confirm that `next` and `qa` still point to its
commit. Just before the stable 0.4.0 release, stop for the owner to back up
and verify the old `main` outside `v*` and start `main` at the accepted
commit. Documentation goes live when `main` advances.

Before the stable tag, fetch and require
`git merge-base --is-ancestor origin/main "$candidate"` to succeed.
Push the lightweight stable tag and `main` together at the accepted commit.
Thereafter `qa` and `main` only fast-forward.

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

Before builds, `release-tag` checks versions and release text. A stable tag
needs one dated changelog heading matching `date-released` in `CITATION.cff`.
Candidate tags run CI and the four artifact builds, and attach the artifacts to a GitHub
prerelease. Stable tags enable all publication jobs in the
[workflow](../../../.github/workflows/publish.yml).

1. `build-wheels` — required library wheels for Linux x86_64, macOS arm64 and Windows x86_64.
2. `build-sdist` — source distribution.
3. `build-gui` — GUI wheels for Linux + macOS.
4. `build-macos-app` — signs the app and verifies it on the mounted DMG.
5. `github-release` — checks all builds, uploads the prepared text and files
   to a draft, verifies the inventory and publishes it before the registries.
6. `publish-pypi` — uploads `nereids` to PyPI (env: `pypi`).
7. `publish-gui-pypi` — uploads `nereids-gui` to PyPI (env: `pypi-gui`).
8. `publish-crates` — publishes `endf-mat`, `nereids-core`, `nereids-endf`,
   `nereids-physics`, `nereids-io`, `nereids-counts`, `nereids-transmission`,
   then `nereids-analysis`.
   `nereids-testref` is development-only. The Python binding and GUI ship as wheels.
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

1. **Visual check** — compare the GitHub release body with the prepared
   text. Verify the three library platforms, source archive, both desktop
   wheels and the macOS DMG.
2. **Docs site rebuilt.** The `docs.yml` workflow re-runs on every push to
   `main`, so the release commit (Step 6) auto-triggers a Pages rebuild.
   Confirm at `https://ornlneutronimaging.github.io/NEREIDS/`:
   - mdBook landing page loads (`/`)
   - rustdoc renders (`/api/`)
   - pdoc Python reference renders (`/python/`) and reflects any new
     `__init__.pyi` surface from this release
3. **Homebrew tap** — visit `https://github.com/ornlneutronimaging/homebrew-nereids`
   and confirm the latest commit there bumped `Casks/nereids.rb`. (The
   workflow's `update-homebrew` job needs `HOMEBREW_TAP_TOKEN`; if absent
   it errors and the tap will be stale.)
4. **Memory**: only update memory if the *release process itself* surfaced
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
Release notes checked against <source file>.
```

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
