# Release process

Releases are driven by a git tag. Pushing a tag of the form `vX.Y.Z` triggers
[`.github/workflows/release.yml`](.github/workflows/release.yml), which verifies the
repository, publishes to crates.io, and creates the GitHub release from the changelog.

Nothing publishes from a branch, and nothing publishes without the checks passing first.

---

## What runs automatically

| Workflow | Trigger | What it does |
| --- | --- | --- |
| [`ci.yml`](.github/workflows/ci.yml) | every push to `main`, every pull request | tests on Linux, macOS and Windows; every feature combination; MSRV; `clippy -D warnings`; `rustfmt`; docs; package verification; semver check; security advisories; coverage |
| [`fuzz.yml`](.github/workflows/fuzz.yml) | weekly, or on demand | fuzzes the CSV loader and keeps any crash as an artefact |
| [`release.yml`](.github/workflows/release.yml) | a `vX.Y.Z` tag, or on demand as a dry run | re-verifies, publishes to crates.io, creates the GitHub release |

The release workflow re-runs the checks rather than trusting CI's earlier verdict on the
same commit, because a release is the one thing that cannot be undone.

---

## One-time setup

Needed once per repository, before the first automated release.

1. **crates.io token.** Generate a token at <https://crates.io/settings/tokens> scoped to
   publishing this crate. Add it as a repository secret named `CARGO_REGISTRY_TOKEN`.
2. **`crates-io` environment.** In *Settings → Environments*, create an environment named
   `crates-io` and add the secret there. Require a reviewer if publishing should need
   human approval — the workflow will then wait for it.
3. **Branch protection on `main`.** Require the `Test`, `Lint`, `Feature combinations`,
   `MSRV`, `Package` and `Semantic versioning` checks to pass before merging.

---

## Releasing

### 1. Decide the version

Semantic versioning, judged from the public API rather than from the size of the diff:

- **Patch** — a fix that changes no signature.
- **Minor** — anything added: a method, a trait, a feature flag, a new implementation of an
  existing trait.
- **Major** — anything removed or changed: a signature, a trait bound, a default, an error
  variant a caller could match exhaustively, or the minimum supported Rust version.

The `Semantic versioning` CI job compares the public API against the last published release
and objects if the version does not account for what changed. Treat its verdict as the
default and override it only with a reason.

### 2. Prepare the commit

```bash
# 1. Update the version.
#    Cargo.toml: version = "X.Y.Z"

# 2. Update CHANGELOG.md.
#    Add a "## X.Y.Z" section. Group entries under Fixed / Changed / Added / Removed.
#    For a fix, say what was actually wrong — a wrong answer needs describing, not naming.

# 3. Update the README where the version appears.
grep -n '"[0-9]\+\.[0-9]\+"' README.md

# 4. Verify locally, exactly as the release workflow will.
cargo fmt --all --check
cargo clippy --all-features --all-targets -- -D warnings
cargo test --all-features
cargo doc --all-features --no-deps
cargo package --all-features

# 5. Read what will actually be published.
cargo package --list --all-features
```

That last step is worth doing by eye. `cargo package` includes everything not covered by
`exclude` in `Cargo.toml`, which is not the same set as everything git tracks.

### 3. Commit, tag and push

```bash
git add -A
git commit -m "chore(release): vX.Y.Z"
git tag -s vX.Y.Z -m "vX.Y.Z"   # -s signs the tag; -a if you have no signing key
git push origin main
git push origin vX.Y.Z
```

The tag push starts the release workflow. It will refuse to continue if the tag disagrees
with the version in `Cargo.toml`, or if `CHANGELOG.md` has no section for it.

### 4. Afterwards

- Check that <https://docs.rs/xgraph> built. Docs.rs builds with `all-features`, as
  configured in `Cargo.toml`; the `Documentation` CI job builds the same way, so a failure
  there is unusual but worth confirming.
- Check the GitHub release notes read correctly — they are lifted from the changelog
  section verbatim.

---

## Rehearsing without publishing

Run the release workflow manually from the Actions tab with **dry run** left enabled. It
performs every check, including building the crate from its packaged archive, and stops
before publishing.

Locally, the equivalent is:

```bash
cargo publish --dry-run --all-features
```

---

## If something goes wrong

**A published version can never be replaced.** `cargo yank` stops new dependants from
resolving to it, but it does not remove it, and anyone with a lockfile pinning it continues
to build against it.

- **Broken release published.** Yank it, fix the problem, publish the next patch version.
  ```bash
  cargo yank --version X.Y.Z
  # after fixing:
  cargo yank --version X.Y.Z --undo   # only if the yank was itself a mistake
  ```
- **Tag pushed with the wrong version.** The workflow's tag check stops it before
  publishing. Delete the tag and push a corrected one:
  ```bash
  git tag -d vX.Y.Z && git push origin :refs/tags/vX.Y.Z
  ```
- **A secret leaked into the published archive.** Yank immediately, revoke the secret, and
  contact the crates.io team — yanking does not delete the archive.

---

## Checklist

```text
[ ] Version bumped in Cargo.toml
[ ] CHANGELOG.md has a section for it, describing what was actually wrong in each fix
[ ] Version references in README.md updated
[ ] cargo fmt --all --check
[ ] cargo clippy --all-features --all-targets -- -D warnings
[ ] cargo test --all-features
[ ] cargo package --list --all-features  — read it
[ ] CI green on main
[ ] Semantic versioning job agrees with the version chosen
[ ] Tag signed and pushed
[ ] docs.rs built
[ ] GitHub release notes read correctly
```
