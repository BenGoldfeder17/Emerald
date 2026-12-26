"""For every test: a temp folder of its own, and a fast HTTPServer.shutdown() by a lower default poll_interval of
BaseServer.serve_forever."""
import os
import shutil
import socketserver
import tempfile

# A server that a test starts removes old encoded pictures from its temp folder (serve/engine/workdir.py): never from the
# user's. What a test leaves behind goes with the folder, all but pytest's own tmp_path folders, which stay where they were.
os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", tempfile.gettempdir())
_temp = tempfile.mkdtemp(prefix="basalt-tests-")
os.environ.update(dict.fromkeys(("TMPDIR", "TEMP", "TMP"), _temp))
tempfile.tempdir = _temp


def pytest_unconfigure(config):
    shutil.rmtree(_temp, ignore_errors=True)


_orig_serve_forever = socketserver.BaseServer.serve_forever


def _fast_serve_forever(self, poll_interval=0.01):
    return _orig_serve_forever(self, poll_interval=poll_interval)


socketserver.BaseServer.serve_forever = _fast_serve_forever
