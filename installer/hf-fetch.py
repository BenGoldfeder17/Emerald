"""Downloads one file from a Hugging Face repo at a pinned revision, through huggingface_hub (a second way in when the
plain HTTPS download fails). Used by install.ps1.

    python -I hf-fetch.py <repo> <filename> <revision> <local-dir>

huggingface_hub 2.8 cannot go on with a partly downloaded file: it starts the file again. When it is stopped from
outside (a closed window, a restart) its partial file stays behind under <local-dir>\\.cache, as large as what had
arrived, so those are removed here first; one that another download has open is left alone.

Exit codes: 0 done; 2 wrong arguments; 3 the download failed (the reason is printed); 130 stopped with Ctrl+C.
"""
import os
import pathlib
import re
import ssl
import sys

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def certificate_refused(e: BaseException | None) -> bool:
    """Whether a certificate that is not trusted is behind the error. The text cannot tell: it is in Windows' language."""
    for _ in range(10):
        if e is None or isinstance(e, ssl.SSLCertVerificationError):
            break
        e = e.__cause__ or e.__context__
    return e is not None and isinstance(e, ssl.SSLCertVerificationError)


def main(argv) -> int:
    if len(argv) != 4:
        print("usage: hf-fetch.py <repo> <filename> <revision> <local-dir>", file=sys.stderr)
        return 2
    repo, filename, revision, local_dir = argv
    for old in (pathlib.Path(local_dir) / ".cache" / "huggingface" / "download").glob("**/*.incomplete"):
        try:
            old.unlink()
        except OSError:
            pass
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(repo_id=repo, filename=filename, revision=revision, local_dir=local_dir)
    except KeyboardInterrupt:
        print("stopped; the file starts from the beginning next time", file=sys.stderr)
        return 130
    except Exception as e:      # huggingface_hub, its HTTP client and the disk each raise their own
        if re.search(r"(?<![\w-])407(?![\w-])", str(e)):
            e = ("the proxy refused the sign-in (HTTP 407). Set the variable HTTPS_PROXY to its address with your name and "
                 "password (http://name:password@proxy:port) and run this again.")
        elif certificate_refused(e):
            e = ("this computer does not trust the certificate that the server answered with. A company network or a security "
                 "program that opens encrypted connections has to have its own certificate installed in Windows.")
        else:
            e = f"{type(e).__name__}: {e}"
        print(f"error: {filename} from {repo} at {revision[:12]} was not downloaded: {e}", file=sys.stderr)
        return 3
    print("downloaded:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
