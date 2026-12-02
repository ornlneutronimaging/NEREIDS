"""The CI budget counts executed cases, including parameterization and retries."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "test_budget", Path(__file__).resolve().parents[1] / "scripts/check_test_budget.py"
)
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)


def test_budget_boundaries_and_repeated_executions():
    budget.enforce(999, 1000)
    for functions, cases in [(1000, 999), (999, 1001)]:
        with pytest.raises(ValueError):
            budget.enforce(functions, cases)
    rust = "test result: ok. 1 passed; 0 failed; 0 ignored;\n"
    xml = "<testsuites><testsuite><testcase/><testcase><skipped/></testcase></testsuite></testsuites>"
    assert budget.executed(rust, xml, 1, 2) == (2, 1, 3)
    # A second execution must be charged, even when it repeats the same test.
    with pytest.raises(ValueError, match="cover the collected suite"):
        budget.executed(rust * 2, xml, 1, 2)
    with pytest.raises(ValueError, match="limit"):
        budget.executed(rust * 999, xml, 999, 2)


def test_budget_rejects_missing_partial_ignored_and_failed_reports():
    ok = "test result: ok. 1 passed; 0 failed; 0 ignored;"
    xml = "<testsuites><testsuite><testcase/></testsuite></testsuites>"
    for rust in ["", ok.replace("1 passed", "0 passed"), ok.replace("1 passed", "0 passed").replace("0 ignored", "1 ignored"), ok.replace("1 passed; 0 failed", "0 passed; 1 failed")]:
        with pytest.raises(ValueError):
            budget.executed(rust, xml, 1, 1)
    for report in ["<testsuites/>", xml.replace("<testcase/>", "<testcase><error/></testcase>")]:
        with pytest.raises(ValueError):
            budget.executed(ok, report, 1, 1)
    with pytest.raises(ValueError):
        budget.collected("", "")


def test_budget_collection_counts_same_names_in_different_harnesses_and_doctests():
    rust = "same_name: test\nsame_name: test\ncrates/example/src/lib.rs - fit (line 9): test\n"
    assert budget.collected(rust, "3 tests collected in 0.01s\n") == (3, 3, 1)
