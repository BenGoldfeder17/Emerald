"""Windows: a program ended by its console (Ctrl+C, its window closed) runs its on_console_end function first, then ends."""
import ctypes
import subprocess
import sys

WM_CLOSE = 0x0010


def main(binary):
    # as in exec_interrupt_test.py: the child gets Ctrl+C even if the runner ignores it, in a console of its own whose
    # window is hidden
    if not ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False):
        raise ctypes.WinError()
    for how in ("interrupt", "close"):
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        proc = subprocess.Popen([binary, "--console-end"], stdout=subprocess.PIPE,
                                creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup)
        try:
            assert proc.stdout.readline().strip() == b"ready"
            sender = subprocess.run([sys.executable, __file__, "--send", how, str(proc.pid)],
                                    creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True, timeout=20)
            assert sender.returncode == 0, sender.stderr
            status = proc.wait(timeout=10)
            said = proc.stdout.read().split()
            assert said == [b"released"], f"{how}: the function ran once before the end: {said}"
            assert status == 0xC000013A, f"{how}: the process ends as without the function: {status:#x}"
            print(f"{how}: ok")
        finally:
            proc.kill()
            proc.wait()
            proc.stdout.close()


def send(how, pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.FreeConsole()   # its own, which has no window
    if not (kernel.AttachConsole(pid) and kernel.SetConsoleCtrlHandler(None, True)):
        raise ctypes.WinError(ctypes.get_last_error())
    if how == "interrupt":
        ok = kernel.GenerateConsoleCtrlEvent(0, 0)
    else:
        kernel.GetConsoleWindow.restype = ctypes.c_void_p
        window = kernel.GetConsoleWindow()
        kernel.FreeConsole()   # the closed window must not end this helper too
        ok = ctypes.windll.user32.PostMessageW(ctypes.c_void_p(window), WM_CLOSE, 0, 0)
    if not ok:
        raise ctypes.WinError()


if __name__ == "__main__":
    if sys.argv[1] == "--send":
        send(sys.argv[2], int(sys.argv[3]))
    else:
        main(sys.argv[1])
