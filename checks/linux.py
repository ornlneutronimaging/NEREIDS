from pathlib import Path
import json
import subprocess
import sys

assert sys.platform == "linux"
assert not subprocess.check_output(["git", "status", "--porcelain"])
src = Path("apps/gui/src/file_dialog/desktop.rs")
original = src.read_bytes()
extra = b"\n" + Path(__file__).with_name("desktop.rs").read_bytes()
command = "cargo test --offline -j1 -p nereids-gui --bin nereids-gui --no-run --message-format=json-render-diagnostics".split()
try:
    src.write_bytes(original + extra)
    rows = subprocess.check_output(command, text=True).splitlines()
finally:
    assert src.read_bytes() == original + extra
    src.write_bytes(original)
binary, = [obj["executable"] for obj in map(json.loads, rows) if obj.get("executable")]

def run(n, *cases):
    out = subprocess.run([binary, "--exact", f"--test-threads={n}", *cases], text=True,
                         stdout=subprocess.PIPE, timeout=60, check=False)
    print(out.stdout, flush=True)
    assert out.returncode == 0 and f"{len(cases)} passed;" in out.stdout

run(1, "file_dialog::desktop::desktop_descriptors")
for i in range(30):
    print(f"Repeat {i+1}/30")
    run(2, "project::tests::independent_panel_settings_and_session_calibration",
        "project::tests::test_declared_mask_must_match_data")
assert not subprocess.check_output(["git", "status", "--porcelain"])
