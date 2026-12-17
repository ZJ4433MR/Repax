"""Build all six manuscript figures from the bundled plotting inputs."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
OUT = ROOT / "output"


def main():
    tex = shutil.which("pdflatex")
    if tex is None:
        raise SystemExit("pdflatex is required for the TikZ overview in Figure 2.")
    OUT.mkdir(exist_ok=True)
    subprocess.run(
        [sys.executable, str(ROOT.parent / "reproduce.py"), "--tables-only"], check=True
    )
    for name in ("plot_routes_and_results.py", "plot_ett_window.py", "plot_matrix.py"):
        subprocess.run([sys.executable, str(SCRIPTS / name)], check=True)
    with tempfile.TemporaryDirectory(prefix="repax-overview-") as directory:
        work = Path(directory)
        source = "repax-overview.tex"
        shutil.copyfile(SCRIPTS / source, work / source)
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "plot_overview_inset.py"),
                str(work / "overview-inset.pdf"),
            ],
            check=True,
        )
        result = subprocess.run(
            [tex, "-interaction=nonstopmode", "-halt-on-error", source],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            raise SystemExit(result.stdout)
        shutil.copyfile(work / "repax-overview.pdf", OUT / "repax-overview.pdf")
    print("Six figure PDFs written to output/")


if __name__ == "__main__":
    main()
