# Checking the candidate

The backup commit contains this directory only. Its first parent is the
combined line. Each row of `heads.tsv` gives the pair, behaviour commit and
documentation commit, separated by tabs. Test the third column. The file is
in ancestry order for the 71 pairs from 2.0 to 5.F. Follow the listed order.
2.18 precedes 2.17, 2.T follows 2.21 and 5.C follows 5.S4.
Rows 2.29 and 2.30 are omitted.
The first pair starts at `96220e7abc0c507ac325392cce3de80d99d0041b`.
The nine core pairs and fourteen nuclear pairs belong to that base and
are checked separately. The gate verifies each pair and its parent against
the table before building.

Extract the kit outside the checkout. Use a full clone with the v0.3.0 tag and shared
history and a clean worktree per job. The checkout must be at a listed head.
For example, from the repository root in a disposable clone, run

```sh
backup=origin/wip/scylla/candidate/line5
tools=$(mktemp -d)
git archive "$backup" checks | tar -x -C "$tools"
git switch --detach "$backup^"
bash "$tools/checks/gate"
```

Use the existing development environment with Rust, cargo-nextest, cached
crates, maturin, pytest and the project test dependencies including h5py.
Activate a virtual environment per job. Set `NARRATION_GUARD` to the installed
guard when it is outside the default Git hooks directory. Provide a separate
Cargo target directory per job. Use an ordinary checkout with no external
source directory in PYTHONPATH. The gate builds the local extension in the
checkout without installing a wheel.

The gate checks the source limits, all Rust targets, the extension,
narration, comments, Python API documentation, test collection, references,
reachability, test count, lean tests, GUI matrix and GUI–Python comparison.
The project exchange check opens synthetic projects, linked files and sessions
and checks resaved reports. The copied fixtures use relative paths. The
probe temporarily extends the GUI tests and restores the source on exit.
See `target/per-head` or set `GATE_LOGS` to a separate log directory.
A successful run ends the steps file with `done`.

## Linux file locks

Run the following separately at 2.3 or later. It requires procfs, the
Linux unshare system call with CLONE_FILES, and cat. The first check starts
the actual launcher before opening a temporary HDF5 file, checks the
launcher's task and child descriptors, and reopens the file while the child
is alive. The next 30 runs pair the two GUI tests on two threads. No picker
or desktop session is needed.

```sh
python "$tools/checks/linux.py"
```
