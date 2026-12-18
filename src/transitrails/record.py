"""Save what a script prints to a file, as well as showing it.

Used by the paper scripts to keep a copy of the numbers behind the manuscript
tables in paper/output/tables/, exactly as printed:

    tee = Tee(TABLES_DIR / "ceilometer.tex")
    print(...)            # shown as usual, and written to the file
    tee.close()

or as a context manager. Starting a new Tee closes any that is still open, so
a cell that stopped with an error before its close() doesn't keep capturing.
"""
import sys
from pathlib import Path


class Tee:
    _active = None

    def __init__(self, path):
        if Tee._active is not None:
            Tee._active.close()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w")
        self._stdout = sys.stdout
        sys.stdout = self
        Tee._active = self

    def write(self, text):
        self._stdout.write(text)
        self._file.write(text)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        if self._file.closed:
            return
        if sys.stdout is self:
            sys.stdout = self._stdout
        self._file.close()
        if Tee._active is self:
            Tee._active = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
