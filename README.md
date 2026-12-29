# Jam-free commons simulations

C and Python implementations for studying payoff alignment and pushing at crowded bottlenecks.

## Setup

Use Python 3.13 and a 64-bit C compiler. Install the Python dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

Build the two shared libraries on Linux.

```sh
gcc -O3 -shared -fPIC -o code/libca.so code/ca.c -lm
gcc -O3 -shared -fPIC -o code/libca2.so code/ca2.c -lm
```

On Windows with MinGW-w64, use these commands.

```powershell
gcc -O3 -shared -o code/ca.dll code/ca.c -lm
gcc -O3 -shared -o code/ca2.dll code/ca2.c -lm
```

## Run a quick check

```sh
python code/automaton.py --quick --out outputs/quick/e
python code/spatial_invasion.py --quick --procs 2 --out outputs/quick/spatial_runs
```

Run `python code/numpy_reference.py` for the multiseed comparison between the NumPy reference and C core at three pushing probabilities.

## Generate simulation results

```sh
python code/automaton.py --out outputs/full/e
python code/spatial_invasion.py --procs 2 --out outputs/full/spatial_runs
python code/spatial_analysis.py outputs/full/spatial_runs outputs/full/spatial
python code/spatial_followup.py outputs/full/spatial_runs outputs/full/spatial outputs/full/spatial --e4 outputs/full/e/E4_sensitivity_curves.csv --procs 2
python code/spatial_cost_variant.py outputs/full/spatial_runs outputs/full/spatial
python code/conflict_game.py outputs/full --conflicts outputs/full/e/E1_conflict_sizes.csv
```

The first two commands generate the run records. The remaining commands use those records to estimate the selection curves, run sensitivity analyses, and compute the local conflict-game results.

## License

The simulation software is available under the [MIT License](LICENSE).
