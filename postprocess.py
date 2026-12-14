"""Verify the computed histories and regenerate the selected figures."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDIES = ("accuracy", "energy", "fracture", "inclusions")


def launch(script, *args):
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, "simulation/" + script, *args], cwd=ROOT, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def collect(study, dims=('2d','3d')):
    base = "fracture_q3" if study == "fracture" else "obstacle_fracture"
    source = ROOT / "results" / base / "paper2_figures"
    target = ROOT / "results/figures"
    target.mkdir(parents=True, exist_ok=True)
    prefix = "fracture" if study == "fracture" else "obstacle"
    for dim in dims:
        for kind in ("evolution", "mechanics", "responses", "topology"):
            for ext in ("png", "pdf"):
                filename = f"{prefix}_{dim}_{kind}.{ext}"
                shutil.copyfile(source / filename, target / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=(*STUDIES, "all", "2d"), nargs="?", default="all")
    parser.add_argument("--time-n", type=int, default=4)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires Python assertions. Disable optimization.")
    for study in STUDIES if args.study == "all" else (args.study,):
        if study == "2d":
            launch("analyze_paired.py", "2d")
            launch("render_fracture_paper2.py", "--planar")
            for name in ("2d_control","2d_circle_lower_opening","2d_circle"):
                launch("analyze_obstacles.py", "--case", name)
            launch("render_obstacles.py", "--dim", "2")
            for group in ("fracture","inclusions"):
                collect(group, ("2d",))
        elif study == "accuracy":
            launch("render_dg.py", "accuracy", "--time-n", str(args.time_n))
        elif study == "energy":
            launch("check_tensor_conventions.py")
            launch("analyze_paired.py", "energy")
            launch("render_dg.py", "energy")
        elif study == "fracture":
            launch("analyze_paired.py", "fracture")
            launch("render_fracture_paper2.py")
            collect(study)
        else:
            launch("analyze_obstacles.py")
            launch("render_obstacles.py")
            collect(study)
    print("Figures written under results/figures")


if __name__ == "__main__":
    main()
