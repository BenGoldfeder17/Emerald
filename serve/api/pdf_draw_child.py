"""The process that draws PDF pages for serve/api/pdf_draw.py, which starts it with nothing but its pipes and holds it to
its limits. PDFium is C++ that reads a stranger's file, so this imports the standard library only, starts none of
PDFium's form code (its build has no script engine), and writes nothing but its answers.

    python -I -S pdf_draw_child.py <PDFium's library>

stdin: the file's length (8 bytes) and the file; then for each page its number from 0 and what to check (CHECK_*).
stdout: the number of pages, -1 for a file PDFium cannot read; then for each page an ANSWER and the picture's rows, blue
first, each filled up to 4 bytes. An ANSWER of width 0 has no picture."""
import ctypes
import math
import struct
import sys

LENGTH, ASKED, PAGES, ANSWER = (struct.Struct(form) for form in ("<Q", "<II", "<i", "<IIQ"))
CHECK_NOTHING, CHECK_PICTURES, CHECK_MASKS = range(3)
LONG_SIDE = 2000                    # pixels: what the models look at, 1414 x 2000 for A4
PIXELS = LONG_SIDE * 1410           # a page more slender than A4 gets as many, on a longer side
LONGEST, SHORTEST = 8000, 64        # a strip of paper beyond both is not drawn
SMALLEST_CHECKED = 64 * 64          # a smaller picture is decoration, as in pdf_scans.MIN_SCAN_PIXELS
MOST_OBJECTS, DEEPEST = 20_000, 8   # looked through for pictures that failed
WITH_ANNOTATIONS, BGR, IMAGE, FORM = 1, 2, 3, 5     # FPDF_ANNOT, FPDFBitmap_BGR, FPDF_PAGEOBJ_IMAGE, FPDF_PAGEOBJ_FORM
P, INT, UINT, FLOAT = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_float
LONG = ctypes.c_ulong
CALLS = {"FPDF_InitLibrary": (None,), "FPDF_LoadMemDocument64": (P, P, ctypes.c_size_t, ctypes.c_char_p),
         "FPDF_GetPageCount": (INT, P), "FPDF_LoadPage": (P, P, INT), "FPDF_ClosePage": (None, P),
         "FPDF_GetPageWidthF": (FLOAT, P), "FPDF_GetPageHeightF": (FLOAT, P),
         "FPDFBitmap_CreateEx": (P, INT, INT, INT, P, INT), "FPDFBitmap_Destroy": (None, P),
         "FPDFBitmap_GetBuffer": (P, P), "FPDFBitmap_GetStride": (INT, P), "FPDFBitmap_GetHeight": (INT, P),
         "FPDF_RenderPageBitmap": (None, P, P, INT, INT, INT, INT, INT, INT),
         "FPDFPage_CountObjects": (INT, P), "FPDFPage_GetObject": (P, P, INT), "FPDFPageObj_GetType": (INT, P),
         "FPDFFormObj_CountObjects": (INT, P), "FPDFFormObj_GetObject": (P, P, LONG),
         "FPDFImageObj_GetBitmap": (P, P), "FPDFImageObj_GetRenderedBitmap": (P, P, P, P),
         "FPDFImageObj_GetImagePixelSize": (INT, P, P, P)}


def load(path: str):
    lib = ctypes.CDLL(path)
    for name, (result, *arguments) in CALLS.items():
        call = getattr(lib, name)
        call.restype, call.argtypes = result, arguments
    lib.FPDF_InitLibrary()
    return lib


def size_of(width: float, height: float) -> tuple[int, int]:
    """The pixels a page of this shape is drawn with; (0, 0) for one that is no page."""
    if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
        return 0, 0
    long, short = max(width, height), min(width, height)
    scale = min(max(LONG_SIDE / long, math.sqrt(PIXELS / long / short)), LONGEST / long)
    w, h = round(width * scale), round(height * scale)
    return (w, h) if min(w, h) >= SHORTEST else (0, 0)


def draw(lib, document, number: int, check: int) -> tuple[int, int, int, bytes]:
    """(width, height, the pixels of the pictures that are not on it, the rows)."""
    page = lib.FPDF_LoadPage(document, number)
    if not page:
        return 0, 0, 0, b""
    try:
        w, h = size_of(lib.FPDF_GetPageWidthF(page), lib.FPDF_GetPageHeightF(page))
        if not w:
            return 0, 0, 0, b""
        stride = (w * 3 + 3) // 4 * 4
        rows = ctypes.create_string_buffer(b"\xff" * (stride * h), stride * h)              # white paper
        bitmap = lib.FPDFBitmap_CreateEx(w, h, BGR, rows, stride)
        if not bitmap:
            return 0, 0, 0, b""
        lib.FPDF_RenderPageBitmap(bitmap, page, 0, 0, w, h, 0, WITH_ANNOTATIONS)
        lib.FPDFBitmap_Destroy(bitmap)
        return w, h, failed(lib, document, page, check) if check else 0, rows.raw
    finally:
        lib.FPDF_ClosePage(page)


def failed(lib, document, page, check: int) -> int:
    """The pixels of the page's pictures that PDFium could not read: it leaves them out and says nothing."""
    pixels, looked = 0, 0
    todo = [(lib.FPDFPage_CountObjects(page), lambda k: lib.FPDFPage_GetObject(page, k), 0)]
    while todo:
        count, get, depth = todo.pop()
        for k in range(count):
            looked += 1
            if looked > MOST_OBJECTS:
                return pixels
            item = get(k)
            kind = lib.FPDFPageObj_GetType(item) if item else 0
            if kind == FORM and depth < DEEPEST:
                todo.append((lib.FPDFFormObj_CountObjects(item), lambda k, form=item: lib.FPDFFormObj_GetObject(form, k), depth + 1))
            elif kind == IMAGE:
                w, h = UINT(), UINT()
                lib.FPDFImageObj_GetImagePixelSize(item, ctypes.byref(w), ctypes.byref(h))
                size = w.value * h.value
                if size >= SMALLEST_CHECKED and not is_read(lib, document, page, item, check):
                    pixels += size
    return pixels


def is_read(lib, document, page, item, check: int) -> bool:
    bitmap = lib.FPDFImageObj_GetBitmap(item)
    if not bitmap:
        return False
    lib.FPDFBitmap_Destroy(bitmap)
    if check < CHECK_MASKS:
        return True
    shown = lib.FPDFImageObj_GetRenderedBitmap(document, page, item)        # with its mask: a broken one hides all of it
    if not shown:
        return False
    data = ctypes.string_at(lib.FPDFBitmap_GetBuffer(shown), lib.FPDFBitmap_GetStride(shown) * lib.FPDFBitmap_GetHeight(shown))
    lib.FPDFBitmap_Destroy(shown)
    return data.count(0) < len(data)


def limit_memory(most: int) -> None:
    """Where there is no Job Object: the address space, before anything of the file is read."""
    try:
        import resource
    except ImportError:
        return
    resource.setrlimit(resource.RLIMIT_AS, (most, most))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def step_down() -> None:
    """Windows: the process gives up what it has as a program of the user's, for good: at the lowest integrity level it can
    neither read nor change the memory of the server or of any other program. Raises when that is not possible."""
    if sys.platform != "win32":
        return
    from ctypes import wintypes

    class Label(ctypes.Structure):
        _fields_ = [("sid", P), ("attributes", wintypes.DWORD)]
    k32, adv = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("advapi32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.LocalFree.argtypes = (P,)
    adv.OpenProcessToken.argtypes = (wintypes.HANDLE, wintypes.DWORD, P)
    adv.ConvertStringSidToSidW.argtypes = (wintypes.LPCWSTR, P)
    adv.GetLengthSid.argtypes = (P,)
    adv.SetTokenInformation.argtypes = (wintypes.HANDLE, INT, P, wintypes.DWORD)
    token, sid = wintypes.HANDLE(), P()
    try:
        if not (adv.OpenProcessToken(k32.GetCurrentProcess(), 0x88, ctypes.byref(token))        # to look and to change
                and adv.ConvertStringSidToSidW("S-1-16-0", ctypes.byref(sid))):                 # untrusted
            raise ctypes.WinError(ctypes.get_last_error())
        label = Label(sid, 0x20)                            # SE_GROUP_INTEGRITY
        if not adv.SetTokenInformation(token, 25, ctypes.byref(label), ctypes.sizeof(label) + adv.GetLengthSid(sid)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        if sid:
            k32.LocalFree(sid)
        if token:
            k32.CloseHandle(token)


def main() -> None:
    if sys.platform == "win32":
        ctypes.WinDLL("kernel32").SetErrorMode(0x8003)      # a crash opens no window and leaves no report
    limit_memory(int(sys.argv[2]))
    lib, inp, out = load(sys.argv[1]), sys.stdin.buffer, sys.stdout.buffer
    step_down()                                             # with its library loaded, before it sees the file
    length, = LENGTH.unpack(inp.read(LENGTH.size))
    file = (ctypes.c_char * max(1, length))()
    if inp.readinto(file) != length:
        return
    document = lib.FPDF_LoadMemDocument64(file, length, None)
    out.write(PAGES.pack(lib.FPDF_GetPageCount(document) if document else -1))
    out.flush()
    while document:
        asked = inp.read(ASKED.size)
        if len(asked) < ASKED.size:
            return
        w, h, lost, rows = draw(lib, document, *ASKED.unpack(asked))
        out.write(ANSWER.pack(w, h, lost))
        out.write(rows)
        out.flush()


if __name__ == "__main__":
    main()
