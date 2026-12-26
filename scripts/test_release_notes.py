import tempfile
import unittest
from pathlib import Path

from release_notes import release_notes


class ReleaseNotes(unittest.TestCase):
    def test_body(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "CHANGELOG.md"
            log.write_text("## [Unreleased]\n\n## [0.4.0] - Date\n### New\nStable\n## [0.3.1]\nOlder\n")
            candidate = root / ".github/release-notes/v0.4.0rc1.md"
            candidate.parent.mkdir(parents=True)
            self.assertEqual(release_notes(root, "v0.4.0rc1"), "### New\nStable\n")
            candidate.write_text("Candidate\n")
            self.assertEqual(release_notes(root, "v0.4.0rc1"), "Candidate\n")
            self.assertEqual(release_notes(root, "v0.4.0"), "### New\nStable\n")
            candidate.write_text(" \n")
            with self.assertRaises(ValueError):
                release_notes(root, "v0.4.0rc1")
            for text in ("## [0.4.01]\nOther\n", "## [0.4.0]\n\n## [0.3.1]\nOlder\n",
                         "## [0.4.0]\n\n[0.4.0]: https://example.org/"):
                log.write_text(text)
                with self.assertRaises(ValueError):
                    release_notes(root, "v0.4.0")


if __name__ == "__main__":
    unittest.main()
