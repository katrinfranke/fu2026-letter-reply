"""Run a script of the ORIGINAL repository, log every file it reads, and redirect its writes to a scratch tree.

    python readtrace.py <log.txt> <redirect_dir> <script.py> [args...]

Reads are logged from the 'open' audit event (Python-level opens: json, np.load, PIL, matplotlib) plus h5py.File.
Writes (mode with w/a/x/+) under PROJECT_DIR or FU26_ORIGINAL_REPO are rewritten to <redirect_dir>/<relative path>, so the old
results tree is never modified. Path.mkdir under PROJECT is allowed (directories already exist there)."""
import builtins, io, os, runpy, sys
from pathlib import Path

log_path, redirect, script, *rest = sys.argv[1:]
PROJECT = os.path.realpath(os.environ.get("PROJECT_DIR", os.environ.get("FU26_DATA", "/nonexistent")))
REDIRECT = Path(redirect)
OLD_REPO = os.path.realpath(os.environ.get("FU26_ORIGINAL_REPO", "/nonexistent"))
reads = set()
# A script from outside this repository (the original working repository) writes into its own results tree: refuse to
# run it unless the tree to protect is named, otherwise nothing would be redirected and its outputs would be overwritten.
_here = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if not os.path.realpath(script).startswith(_here + os.sep) and PROJECT == "/nonexistent":
    sys.exit("readtrace: set PROJECT_DIR (or FU26_DATA) to the results tree of the script you run; writes under it are "
             "redirected. Refusing to run without it.")


def _redir(file, mode):
    if isinstance(file, int):
        return file
    p = os.path.realpath(os.fspath(file))
    for root, tag in ((PROJECT, "project"), (OLD_REPO, "old_repo")):
        if any(c in mode for c in "wax+") and p.startswith(root + os.sep):
            new = REDIRECT / tag / os.path.relpath(p, root)
            break
    else:
        return file
    if True:
        new.parent.mkdir(parents=True, exist_ok=True)
        return str(new)
    return file


_open = io.open


def patched_open(file, mode="r", *a, **k):
    return _open(_redir(file, mode), mode, *a, **k)


builtins.open = patched_open
io.open = patched_open


def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
        if not any(c in (mode or "r") for c in "wax+"):
            reads.add(os.path.realpath(os.fsdecode(args[0])))


sys.addaudithook(hook)

try:
    import h5py
    _F = h5py.File.__init__

    def _init(self, name, mode="r", *a, **k):
        if isinstance(name, (str, os.PathLike)):
            if mode in ("r", None):
                reads.add(os.path.realpath(os.fspath(name)))
            else:
                name = _redir(name, "w")
        return _F(self, name, mode, *a, **k)
    h5py.File.__init__ = _init
except ImportError:
    pass

sys.argv = [script, *rest]
sys.path.insert(0, str(Path(script).resolve().parent))
try:
    runpy.run_path(script, run_name="__main__")
finally:
    keep = sorted(r for r in reads if not r.startswith(("/usr", "/proc", "/sys", "/dev", "/etc")) and "site-packages" not in r
                  and "/.venv" not in r and not r.endswith((".py", ".pyc", ".so", ".ttf", ".afm", ".otf")) and "matplotlib" not in r
                  and "fontlist" not in r)
    Path(log_path).write_text("\n".join(keep) + "\n")
    print(f"READTRACE {len(keep)} files -> {log_path}", file=sys.stderr)
