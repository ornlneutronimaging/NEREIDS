# Releases

Merge feature and release-preparation PRs into `next`. Set the package
versions to the intended stable version before cutting a candidate. Both
`qa` and `main` accept fast-forwards only and never receive merges.

## Cut a candidate

After the server tests pass on `next`, hold that commit while QA evaluates
it. Fast-forward `qa` and push a lightweight candidate tag together. For example:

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
