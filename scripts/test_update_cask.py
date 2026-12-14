import tempfile
import unittest
from pathlib import Path

from update_cask import update_cask


class CaskUpdate(unittest.TestCase):
    def test_template(self):
        template = (Path(__file__).resolve().parents[1] / "homebrew/nereids.rb").read_text()
        version, = [line for line in template.splitlines() if line.strip().startswith("version ")]
        checksum, = [line for line in template.splitlines() if line.strip().startswith("sha256 ")]
        self.assertRegex(checksum, r'^  sha256 "[0-9a-f]{64}"$')
        digest = "ab" * 32
        expected = template.replace(version, '  version "9.8.7"').replace(checksum, f'  sha256 "{digest}"')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nereids.rb"
            for start in (template, template.replace(checksum, "  sha256 :no_check")):
                path.write_text(start)
                update_cask(path, "9.8.7", digest)
                self.assertEqual(path.read_text(), expected)

            for start, tag, sha in (
                (template.replace(version, ""), "9.8.7", digest),
                (template.replace(checksum, ""), "9.8.7", digest),
                (template + "\n" + version, "9.8.7", digest),
                (template + "\n  sha256 :no_check", "9.8.7", digest),
                (template + "\n  sha256 :invalid", "9.8.7", digest),
                (template, "9.8.7rc1", digest),
                (template, "9.8.7", digest[:-1]),
                (template, "9.8.7", "z" * 64),
            ):
                path.write_text(start)
                with self.assertRaises(ValueError):
                    update_cask(path, tag, sha)
                self.assertEqual(path.read_text(), start)


if __name__ == "__main__":
    unittest.main()
