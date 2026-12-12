import os
import subprocess
import sys


def check_gui():
    subprocess.run([sys.executable, "scripts/check_guide_images.py"], check=True)
    subprocess.run(
        ["cargo", "test", "-j", "2", "-p", "nereids-gui", "--bin", "nereids-gui", "--",
         "--include-ignored", "--exact",
         "walkthrough::surface::default_layout_for_all_inputs",
         "walkthrough::fit_reports",
         "walkthrough::tool_reports",
         "walkthrough::feedback::reports_and_actions",
         "walkthrough::accessible_workflow_steps",
         "walkthrough::both_panels_fit_and_restore_a_pixel",
         "walkthrough::configured_single_and_natural_group",
         "walkthrough::measured_tiff_axis_and_normalization",
        ],
        env={**os.environ, "NEREIDS_DISPLAY_MATRIX": "1", "RUST_TEST_THREADS": "2"},
        check=True,
    )


if __name__ == "__main__":
    check_gui()
