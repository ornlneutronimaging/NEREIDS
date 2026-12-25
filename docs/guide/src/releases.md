# Releases

Merge feature and release-preparation PRs into `next`. Set the package
versions to the intended stable version before cutting a candidate. Both
`qa` and `main` accept fast-forwards only and never receive merges.

## Prepare the release

The manifests already say 0.4.0. Keep the candidate suffix on the tag only.
For a new version, `pixi run bump-version X.Y.Z` rolls the changelog and
updates the citation. When the version matches, it exits without doing either.

For 0.4.0, keep the notes under `## [0.4.0] - Unreleased` until release
preparation. Before cutting the final candidate, set the release date in
that heading and in `CITATION.cff` (`date-released`). Restore an empty
`## [Unreleased]` above it and set the comparison links to
`v0.4.0...HEAD` and `v0.3.1...v0.4.0`, respectively. If either date changes,
test the updated commit and cut another candidate.

Run `scripts/check.sh` before committing. Check the workspace
version, the eight internal dependency versions and the eleven workspace
entries in `Cargo.lock`. Both Python packages and the `nereids-gui` extra
pin must match. Verify the README, citation and changelog before merging.
Keep the Homebrew template paired with its verified DMG checksum.

## Cut a candidate

For both candidate and stable tags, the tagged commit must have been the
head of a push to `next` with a successful CI run. An intermediate commit
in a multi-commit push gets no CI run of its own. The release workflow also
runs the local reachability, Clippy and rustdoc checks and the cask update test.

After the server tests and push CI pass on `next`, hold that commit while QA
evaluates it. Fast-forward `qa` and push a lightweight candidate tag together.
For example, use these commands for the first 0.4.0 candidate.

```sh
git fetch origin &&
  git tag --no-sign v0.4.0rc1 origin/next &&
  git push --atomic origin refs/tags/v0.4.0rc1:refs/heads/qa refs/tags/v0.4.0rc1
```

Candidate tags use `vX.Y.ZrcN`, `vX.Y.ZalphaN`, or `vX.Y.ZbetaN`. A hyphen
before the label and a dot before the number are optional, as in `v0.4.0-rc.1`.
The tag runs CI and attaches wheels, the source distribution, and the macOS
DMG to a GitHub prerelease. Package registries and Homebrew receive only
stable releases. If fixes are needed, merge them into `next` and cut a new
candidate with the next RC number.

## Publish the accepted candidate

Verify that `next` and `qa` still point to the accepted candidate. Fast-forward
`main` and push the lightweight stable tag on that exact commit:

```sh
git fetch --tags origin &&
  candidate=$(git rev-parse refs/tags/v0.4.0rc1) &&
  test "$(git rev-parse origin/next)" = "$candidate" &&
  test "$(git rev-parse origin/qa)" = "$candidate" &&
  git tag --no-sign v0.4.0 "$candidate" &&
  git push --atomic origin refs/tags/v0.4.0:refs/heads/main refs/tags/v0.4.0
```

The stable tag `vX.Y.Z` triggers publication to PyPI and crates.io, creates
the GitHub Release, and updates Homebrew. The numeric version in either tag
must match the Cargo workspace and both Python package manifests. Documentation
builds on all three branches and goes live from `main` when it advances.
Resume feature merges once all three branches point to the released commit.

Use archive tags outside the `v*` namespace. For example, reserve
`archive/main-pre-0.4.0` for the owner's one-time backup of the old `main`.
Every tag beginning with `v` starts the publish workflow.

## Refresh the cask template

Once the stable DMG is available, verify its SHA-256 against the GitHub
release asset digest. In a follow-up PR to `next`, update the template
version and checksum together. For 0.4.0, set `SHA256` to the verified
64-digit hexadecimal digest before running these commands.

```sh
python3 scripts/update_cask.py homebrew/nereids.rb 0.4.0 "$SHA256"
python3 scripts/test_update_cask.py
```
