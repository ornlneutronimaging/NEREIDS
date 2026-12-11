import json
from pathlib import Path

import pytest

from scripts.test_tiers import tier


def pytest_addoption(parser):
    parser.addoption("--tier-pass", choices=["collect", "lean", "gate", "open"], default="lean")
    parser.addoption("--tier-json")


def pytest_configure(config):
    for name in ("slow", "open"):
        config.addinivalue_line("markers", f"{name}(reason): server test tier")


def pytest_collection_modifyitems(config, items):
    selected = []
    deselected = []
    reasons = {}
    remove = []
    phase = config.getoption("--tier-pass")
    for item in items:
        for node, mark in item.iter_markers_with_node():
            if mark.name not in ("slow", "open", "skip", "skipif"):
                continue
            reason = mark.kwargs.get("reason", mark.args[0] if mark.args else None)
            if mark.name == "skipif" and isinstance(reason, str) and reason.endswith(" not installed"):
                continue
            try:
                level = tier(reason)
            except ValueError as error:
                raise pytest.UsageError(f"{item.nodeid}: {error}") from error
            if mark.name in ("slow", "open") and mark.name != level:
                raise pytest.UsageError(f"{item.nodeid}: marker and reason disagree")
            if item.nodeid in reasons and reasons[item.nodeid] != reason:
                raise pytest.UsageError(f"{item.nodeid}: competing tier markers")
            reasons[item.nodeid] = reason
            if mark.name in ("skip", "skipif"):
                remove.append((node, mark))
        reason = reasons.get(item.nodeid, "")
        include = (phase == "collect" or phase == "lean" and not reason or
                   phase == "gate" and not reason.startswith("open:") or
                   phase == "open" and reason.startswith("open:"))
        (selected if include else deselected).append(item)
    for node, mark in remove:
        if mark in node.own_markers:
            node.own_markers.remove(mark)
    if output := config.getoption("--tier-json"):
        if phase == "open":
            reasons = {item.nodeid: [reasons[item.nodeid], False] for item in selected}
        Path(output).write_text(json.dumps(reasons))
    config.hook.pytest_deselected(items=deselected)
    items[:] = selected


def pytest_sessionfinish(session):
    config = session.config
    output = config.getoption("--tier-json")
    if config.getoption("--tier-pass") != "open" or not output or not Path(output).exists():
        return
    results = json.loads(Path(output).read_text())
    stats = config.pluginmanager.get_plugin("terminalreporter").stats
    for status in ("passed", "failed", "error", "skipped", "xfailed"):
        for record in stats.get(status, []):
            if record.nodeid in results:
                results[record.nodeid][1] = status == "passed"
    Path(output).write_text(json.dumps(results))
