"""Takes the place of tools/convert/convert.py in a scratch tree of scenarios-helper.ps1 (the real one is convert_real.py beside
it) and spoils one conversion, as EMERALD_TEST_CONVERT says:

    kill:<n>   the installer and this process are ended at the n-th time the converter waits for the disk: 1 and 2 while it keeps
               the old header and list of tensors, 3 before the pack's new header is written, 4 after it, 5 when all is written
    full       the disk is full in the middle of the pack's new part
    wrong      the pack's new part gets a wrong byte
    fail       nothing is done
    link       another folder gets the pack by a hard link while the converter works: <pack>/../../linked.basalt
"""
import os
import pathlib
import runpy
import sys

here = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent), str(here)]
import model_file  # noqa: E402

how = os.environ.get("EMERALD_TEST_CONVERT", "") if "--roll-back" not in sys.argv else ""
if how == "link":
    pack = pathlib.Path(sys.argv[sys.argv.index("--into") + 1])
    os.link(pack, pack.parent.parent / "linked.basalt")
if how == "fail":
    sys.exit("convert: something is wrong")
if how.startswith("kill:"):
    import psutil
    left, sync = int(how[5:]), model_file._sync

    def cut(f):
        global left
        sync(f)
        left -= 1
        if left == 0:
            for p in psutil.Process().parents():
                if p.name().lower() == "powershell.exe":
                    p.kill()
                    break
            os._exit(9)
    model_file._sync = cut
if how == "full":
    class Full:
        """The pack, with a drive that takes 100,000 more bytes."""

        def __init__(self, f):
            self.f, self.room = f, 100_000

        def write(self, b):
            self.room -= len(b)
            if self.room < 0:
                raise OSError(28, "No space left on device")
            return self.f.write(b)

        def __getattr__(self, name):
            return getattr(self.f, name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

    def opened(path, mode="r", *a, **k):
        f = open(path, mode, *a, **k)
        return Full(f) if mode == "r+b" else f
    model_file.open = opened
try:
    runpy.run_path(str(here / "convert_real.py"), run_name="__main__")
finally:
    if how == "wrong":
        pack = pathlib.Path(sys.argv[sys.argv.index("--into") + 1])
        with open(pack, "r+b") as f:
            f.seek(-200_000, os.SEEK_END)
            b = f.read(1)
            f.seek(-1, os.SEEK_CUR)
            f.write(bytes([b[0] ^ 1]))
