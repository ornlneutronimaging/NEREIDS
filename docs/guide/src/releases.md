# Releases

Merge release preparation into `next`. Promote the tested commit to `qa`
and then to `main`. Neither branch takes merges.

## Prepare the release

Use 0.4.0, already in the manifests. Only the candidate tag gets a suffix.
For a new version, `pixi run bump-version X.Y.Z` rolls the changelog and
dates the citation. If the version matches, the script does neither.

The first candidate may leave the changelog and citation dates open.
Before acceptance, replace `Unreleased` in the 0.4.0 heading with the intended
release date and add `date-released` to `CITATION.cff` with the same date.
Keep an empty `## [Unreleased]` above 0.4.0. The comparison links are
`v0.4.0...HEAD` for Unreleased and `v0.3.1...v0.4.0` for 0.4.0.
Before accepting any candidate, check both dates on its commit against
the intended release date, even if the version bump was skipped. If either
is wrong, correct it on `next`, retest and cut a new candidate.

Run `scripts/check.sh` before committing. Check the workspace version, eight
internal dependency versions and eleven workspace entries in `Cargo.lock`.
Both Python packages and the `nereids-gui` extra pin must match. Verify
the README. Keep the Homebrew template paired with its verified DMG checksum.

Candidates require `.github/release-notes/<tag>.md`, while stable tags use
the dated changelog section if that file is absent.

For a dry run, run `gh workflow run publish.yml --ref next -f dry_run=true`,
check the artifact builds and stop here. Leave branches and tags untouched.

Before retrying a failed publish run, check [GitHub Releases](https://github.com/ornlneutronimaging/NEREIDS/releases).
If the release or prerelease is public, do not rerun the workflow. It deletes
and reuploads public assets before failing the draft check.

## Cut a candidate

For both candidate and stable tags, the tagged commit must have been the
head of a push to `next` with a successful CI run. An intermediate commit
in a multi-commit push gets no CI run of its own. Publish also runs the
reachability, Clippy, rustdoc and cask update checks.

After server tests and push CI pass, hold `next` through acceptance.
Set `RC_TAG` to an unused candidate tag such as `v0.4.0rc1`. Create or
fast-forward `qa` and push the lightweight tag together. Leave `main`
where it is so the live guide still matches the published packages.

```sh
git fetch --tags origin &&
  candidate=$(git rev-parse origin/next) &&
  git tag --no-sign "${RC_TAG:?}" "$candidate" &&
  git push --atomic origin "refs/tags/$RC_TAG:refs/heads/qa" "refs/tags/$RC_TAG"
```

Candidate tags use `vX.Y.ZrcN`, `vX.Y.ZalphaN` or `vX.Y.ZbetaN`. A hyphen
before the label and a dot before the number are optional, as in `v0.4.0-rc.1`.
The tag runs CI and attaches wheels, the source distribution and the macOS
DMG to a GitHub prerelease. Package registries and Homebrew receive only
stable releases. For fixes, merge into `next` and cut a new candidate.

## One-time transition for 0.4.0

`main` and `next` diverged after 0.3.0. Once QA accepts a tagged candidate
and the stable release is ready, stop for the repository owner.

1. Back up the old `main` tip as `archive/main-pre-0.4.0` and verify the
   remote backup. Keep archive tags outside `v*`, which starts publication.
2. Verify that `next` and `qa` still point to the accepted tag's commit and
   that the backup still matches `main`. A GitHub rule blocks deletion and
   rewriting of `main`, `qa` and `next`. The owner must temporarily allow
   the update to `main`, set it to the accepted commit and immediately
   restore the rule. From then on `qa` and `main` only fast-forward.

## Publish the accepted candidate

Set `ACCEPTED_TAG` to the tag QA accepted. Before the stable tag, verify
that `next` and `qa` still point to its commit and that `main` is an
ancestor of that commit. Stop if any check fails.

```sh
git fetch --tags origin &&
  candidate=$(git rev-parse "refs/tags/${ACCEPTED_TAG:?}^{commit}") &&
  test "$(git rev-parse origin/next)" = "$candidate" &&
  test "$(git rev-parse origin/qa)" = "$candidate" &&
  git merge-base --is-ancestor origin/main "$candidate" &&
  git tag --no-sign v0.4.0 "$candidate" &&
  git push --atomic origin refs/tags/v0.4.0:refs/heads/main refs/tags/v0.4.0
```

The stable tag `vX.Y.Z` triggers publication to PyPI and crates.io, creates
the GitHub Release and updates Homebrew. The numeric version in either tag
must match the Cargo workspace and both Python manifests. Documentation
builds on all three branches and goes live from `main` when it advances.
Resume feature merges once all three branches point to the released commit.

## Refresh the cask template

Once the stable DMG is available, verify its SHA-256 against the GitHub
release asset digest. In a follow-up PR to `next`, update the template
version and checksum together. For 0.4.0, set `SHA256` to the verified
64-digit hexadecimal digest before running these commands.

```sh
python3 scripts/update_cask.py homebrew/nereids.rb 0.4.0 "$SHA256"
python3 scripts/test_update_cask.py
```
