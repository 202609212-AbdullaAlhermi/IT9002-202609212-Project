"""The "Run on Google Colab" cell, shared by the three notebook builders (inserted right after each notebook's title).

On your own computer the cell does nothing. On Colab it gets the project (git clone of the repository if its URL is known,
otherwise the submission ZIP from Google Drive), installs the pinned requirements (keeping Colab's own CUDA torch and
Jupyter), and moves into the project's notebooks/ folder; the normal setup cell then finds the project root and fetches or
rebuilds the data.

IT9002_SIMULATE_COLAB=1 makes the cell take the Colab path on a normal computer for testing:
no Drive mount, the ZIP path and the /content folder come from IT9002_COLAB_ZIP / IT9002_COLAB_BASE, and pip only does a
dry run so the local environment is not changed.
"""

COLAB_MD = r"""
## ▶ Run on Google Colab (skip this on your own computer)
Runtime → Change runtime type → **GPU**, then Runtime → **Run all**. The cell below gets the project (GitHub, or the submission
ZIP in `MyDrive/IT9002_202609212.zip`), installs the pinned packages and moves into the project; locally it does nothing.
Colab has no trained models (`models/` is too large), so cells that need them print **SKIPPED** and show the outputs of the real
run, labelled SAVED.
"""

COLAB_CODE = r'''
# ==== RUN ON GOOGLE COLAB - does nothing on your own computer ====
import os, sys, subprocess, zipfile
from pathlib import Path
SIMULATE = os.environ.get("IT9002_SIMULATE_COLAB") == "1"
IN_COLAB = "google.colab" in sys.modules or SIMULATE
GITHUB_URL = "[GitHub repository URL]"
ZIP_PATH = "/content/drive/MyDrive/IT9002_202609212.zip"

def find_root(start):
    """The project folder = the first folder, going upwards, that contains project_info.json."""
    return next((d for d in [start, *start.parents] if (d / "project_info.json").exists()), None)

if IN_COLAB:
    base = Path(os.environ.get("IT9002_COLAB_BASE", "/content"))
    root = find_root(Path.cwd())
    if root is None and GITHUB_URL.startswith("https://github.com/"):
        clone = base / "IT9002_project"
        if not clone.exists():
            r = subprocess.run(["git", "-c", "credential.helper=", "clone", "--depth", "1", GITHUB_URL, str(clone)],
                               env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), capture_output=True, text=True)
            if r.returncode != 0:
                print("Could not clone the repository (it may be private); using the submission ZIP from Google Drive.")
        root = clone if (clone / "project_info.json").exists() else None
    if root is None:
        if not SIMULATE:
            from google.colab import drive
            drive.mount("/content/drive")
        zp = Path(os.environ.get("IT9002_COLAB_ZIP", ZIP_PATH))
        assert zp.exists(), f"Upload the submission ZIP to Google Drive and set ZIP_PATH (not found: {zp})"
        with zipfile.ZipFile(zp) as z:
            root = base / z.namelist()[0].split("/")[0]
            if not root.exists():
                z.extractall(base)
    os.chdir(root / "notebooks")
    keep = ("torch", "jupyterlab", "ipykernel", "nbformat", "nbconvert", "nbclient")
    reqs = [l.strip() for l in (root / "requirements.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#") and not l.split("==")[0].strip().lower().startswith(keep)]
    (root / "requirements_colab.txt").write_text("\n".join(reqs) + "\n")
    loaded = {m: sys.modules[m].__version__ for m in ("numpy", "pandas", "scipy", "sklearn") if m in sys.modules}
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(root / "requirements_colab.txt")]
                   + (["--dry-run"] if SIMULATE else []), check=True)
    pins = dict(l.split("==") for l in reqs if "==" in l)
    stale = [m for m, v in loaded.items() if pins.get({"sklearn": "scikit-learn"}.get(m, m), v) != v]
    if stale and not SIMULATE:
        raise RuntimeError(f"New versions of {stale} were installed: Runtime -> Restart session, then Run all again.")
    from importlib.metadata import version
    print(f"Colab: project folder {root} | pinned requirements {'checked (dry run)' if SIMULATE else 'installed'} | "
          f"torch {version('torch')} kept")
else:
    print("Not on Colab: nothing to do here.")
'''

# fill in the repository URL from project_info.json (the one place where it is edited)
import json as _json
from pathlib import Path as _Path
_url = _json.loads((_Path(__file__).resolve().parents[2] / "project_info.json").read_text(encoding="utf-8")).get("GITHUB_URL", "")
if _url.startswith("https://github.com/"):
    COLAB_CODE = COLAB_CODE.replace('GITHUB_URL = "[GitHub repository URL]"', f'GITHUB_URL = "{_url}"')
