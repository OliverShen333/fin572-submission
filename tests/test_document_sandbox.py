"""Compile with system TeX inside the same isolated document sandbox."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from fmbuffer.runner.contracts import Task
from fmbuffer.runner.sandbox import command

ROOT = Path(__file__).resolve().parents[1]


class DocumentSandbox(unittest.TestCase):
    @unittest.skipUnless(shutil.which('bwrap') and shutil.which('pdflatex'), 'System document tools unavailable')
    def test_document_tools_and_access_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            workspace = base/'workspace'
            workspace.mkdir()
            sentinel = base/'private.txt'
            sentinel.write_text('concealed')
            task = Task('document_probe', 'paper', 'fmbuffer.paper.build', (), (), (), ())
            args = command(task, ROOT, workspace, workspace, 1)
            code = '\n'.join([
                'from pathlib import Path',
                'import subprocess',
                f'assert not Path({str(sentinel)!r}).exists()',
                "assert not Path('/job/reference/fixture.csv').exists()",
                "assert len(Path('/proc/net/route').read_text().splitlines()) == 1",
                "for filename in ('/package/paper/main.tex', '/etc/texlive/web2c/texmf.cnf', '/var/lib/texmf/web2c/pdftex/pdflatex.fmt'):",
                '    try:',
                "        Path(filename).open('ab').close()",
                '    except OSError:',
                '        continue',
                '    raise AssertionError(filename)',
                r"Path('/runtime/main.tex').write_text(r'\documentclass{article}\begin{document}Document probe\end{document}')",
                "result = subprocess.run(['pdflatex','-halt-on-error','-interaction=nonstopmode','main.tex'],cwd='/runtime',capture_output=True,text=True)",
                "assert result.returncode == 0, result.stdout+result.stderr",
                "assert Path('/runtime/main.pdf').read_bytes().startswith(b'%PDF-')",
            ])
            args[-5:] = [sys.executable, '-c', code]
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual(sentinel.read_text(), 'concealed')
