"""The source digest covers every source, configuration and requirement file and ignores compiled caches."""
from pathlib import Path
import tempfile
import unittest

from fmbuffer.runner.receipts import source_digest


class SourceDigest(unittest.TestCase):
    def test_every_executed_source_file_changes_the_digest(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            stata = root / "src/fmbuffer/replication/stata"
            stata.mkdir(parents=True)
            (root / "config").mkdir()
            (root / "requirements.txt").write_text("numpy==1\n")
            (root / "config/stages.toml").write_text("a = 1\n")
            (root / "src/fmbuffer/module.py").write_text("x = 1\n")
            (stata / "regression.do").write_text("regress y x\n")
            (stata / "helper.mata").write_text("void f() {}\n")
            base = source_digest(root, "compute")
            for relative, text in (("src/fmbuffer/replication/stata/regression.do", "regress y x, robust\n"),
                                   ("src/fmbuffer/replication/stata/helper.mata", "void g() {}\n"),
                                   ("src/fmbuffer/module.py", "x = 2\n"),
                                   ("config/stages.toml", "a = 2\n"),
                                   ("requirements.txt", "numpy==2\n")):
                path = root / relative
                original = path.read_text()
                path.write_text(text)
                self.assertNotEqual(source_digest(root, "compute"), base, relative)
                path.write_text(original)
                self.assertEqual(source_digest(root, "compute"), base, relative)
            cache = root / "src/fmbuffer/__pycache__"
            cache.mkdir()
            (cache / "module.cpython-39.pyc").write_bytes(b"\0")
            self.assertEqual(source_digest(root, "compute"), base)


if __name__ == "__main__":
    unittest.main()
