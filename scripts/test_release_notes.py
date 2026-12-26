import tempfile
import unittest
from pathlib import Path

from release_notes import release_notes


class ReleaseNotes(unittest.TestCase):
    def test_body(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log, citation = root / "CHANGELOG.md", root / "CITATION.cff"
            candidate = root / ".github/release-notes/v0.4.0rc1.md"
            candidate.parent.mkdir(parents=True)
            candidate.write_text("Candidate\n")
            self.assertEqual(release_notes(root, "v0.4.0rc1"), "Candidate\n")
            header = "## [0.4.0] - 2024-02-29\n"
            log.write_text("## [Unreleased]\n" + header + "### New\nStable\n## [0.3.1]\nOlder\n")
            citation.write_text("date-released: 2024-02-29\n")
            self.assertEqual(release_notes(root, "v0.4.0"), "### New\nStable\n")
            with self.assertRaises(ValueError):
                release_notes(root, "v0.4.0rc2")
            candidate.write_text(" \n")
            with self.assertRaises(ValueError):
                release_notes(root, "v0.4.0rc1")
            for text in ("", header, header + "\n## [0.3.1]\nOlder\n", header + "[0.4.0]: link"):
                log.write_text(text)
                with self.assertRaises(ValueError):
                    release_notes(root, "v0.4.0")
            candidate.with_name("v0.4.0.md").write_text("Override")
            self.assertEqual(release_notes(root, "v0.4.0"), "Override")
            for heading, value in [(header * 2, "2024-02-29"), (header, ""), (header, "2024-03-01"),
                                   ("## [0.4.0] - Unreleased", "Unreleased"),
                                   ("## [0.4.0] - 2025-02-29", "2025-02-29")]:
                log.write_text(heading)
                citation.write_text(f"date-released: {value}\n" if value else "")
                with self.assertRaises(ValueError):
                    release_notes(root, "v0.4.0")


if __name__ == "__main__":
    unittest.main()
