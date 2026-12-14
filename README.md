# Structure-Preserving Discontinuous Galerkin Framework for Phase-Field Damage

Yang Liu and Guang-an Zou

Standalone Python implementation. The solvers use NumPy and SciPy. Matplotlib and VTK are used for postprocessing. The repository includes all input meshes. No FreeFEM executable or external simulation directory is required.

## Quick start

From this directory, use a Python 3.10 or 3.11 environment.

```sh
python -m pip install -r requirements.txt
python run.py quick
python verify.py quick
```

The quick run computes the two-dimensional energy test, the control without auxiliary lifting and a product-flux patch test. Check `results/dg_verified/2d/diagnostics.csv` for the energy and jump histories. For numerical solves alone, installing NumPy and SciPy is sufficient.

## Reproduce the figures

Use the same study name in all three commands. For example, to compute and plot the five planar fracture cases, run

```sh
python run.py 2d
python verify.py 2d
python postprocess.py 2d
```

| Study | Experiments | Figures |
| --- | --- | --- |
| `accuracy` | Spatial and temporal manufactured solutions | 1 |
| `energy` | 2D and 3D DG relaxation, patch tests and lifting controls | 2 |
| `2d` | 2D opening, mixed loading, disk and control | 3–6, 11–14 |
| `fracture` | Paired notched plates, opening and mixed loading | 3–10 |
| `inclusions` | Disk and sphere, including controls | 11–18 |
| `all` | All production solves | 1–18 |

```sh
python run.py all --recheck
python verify.py all
python postprocess.py all
```

The full 3D fracture suite can take many hours. Use `python run.py smoke` for the DG energy suite and reduced-load tests of both fracture geometries. The short cases go into `results/smoke/`. Run `python run.py --help` for individual case names. A repeat solve replaces the files for the chosen case. Move previous results aside to retain them.

## Implementation

- `simulation/fem.py` defines simplex gradients, mass matrices, quadrature and sparse assembly.
- `simulation/dg.py` implements affine discontinuous elements, symmetric interior penalties, the Mandel representation of the elastic square root, midpoint initialization and BDF2. The tensor mass block is eliminated locally. Interior faces use the average of the full product and the transpose coupling in the auxiliary equation.
- `simulation/fracture.py` implements continuous P1 irreversible AT2 with quasi-static elasticity, alternating minimization, active sets and load cutbacks. Prescribed degrees of freedom are eliminated directly. The reactions use virtual work on the top grip.
- `meshes/*.npz` stores only geometry and topology from the original calculations. Each archive contains `points`, zero-based `cells`, `region`, `facets` and `labels`. Region 2 marks the inclusion. The disk opening test uses a reflected triangulation with physical grip labels restored. The 3D notched meshes have three layers over thickness 0.12.
- `verify.py` reads the independent archived benchmarks in `reference.json`. The solvers do not read benchmark results. Sparse factorization and floating-point differences can affect adaptive steps and fracture branches.
- `postprocess.py` reads the computed CSV and VTU files, verifies the raw fields and produces PDF and PNG figures under `results/figures/`. Open a case's `solution.pvd` in ParaView to inspect individual states. Rendering uses display-only smoothing. The 3D renderer needs OpenGL.

The spatial grids have N = 5, 10, 20, 40, 80. The time study defaults to N = 4, the grid used to compute the archived errors. To run the N = 100 variant, use `python run.py accuracy --time-n 100` and `python postprocess.py accuracy --time-n 100`. This variant is expensive and has separate output paths. The archived temporal benchmarks apply to N = 4. The `--recheck` option adds the initial projection and half-step spatial experiments.

## 中文运行提示

在本文件夹内安装依赖后，运行 `python run.py quick` 做快速测试，运行 `python verify.py quick` 与原始结果对照。完整计算使用 `python run.py all --recheck`，绘图使用 `python postprocess.py all`。数值求解和绘图可在不同的 Python 环境中运行。
