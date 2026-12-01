"""Which code produced a result: the repo commit and whether the code had uncommitted changes."""
import subprocess

from fu2026_letter_reply.paths import REPO


def git_state():
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "src", "analysis", "figures"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return dict(git_commit=commit, git_dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        return dict(git_commit=None, git_dirty=None)
