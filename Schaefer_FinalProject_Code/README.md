# Single-trial rat ABR and the App Swedish variant

Amelia Schaefer, MCB 493 final project.

Question: is wave II of the auditory brainstem response larger in App Swedish
knock-in rats than in humanized control rats once age is taken into account?

## Files

| File | What it does |
|---|---|
| `abr_tools.py` | All functions (loading, filtering, rejection, peaks, ITPC, jitter, permutation tests) |
| `01_process_recordings.ipynb` | Raw CSV recordings to per-session and per-rat tables in `results/` |
| `02_genotype_report.ipynb` | Tables in `results/` to every statistic and figure in the report |
| `results/` | Saved tables and figures, so notebook 02 runs without the raw data |

## How to run

1. Install Python 3.10 or newer, then `pip install -r requirements.txt`.
2. To remake the report figures only, open `02_genotype_report.ipynb` and choose
   Kernel > Restart Kernel and Run All Cells. No download is needed.
3. To start from the recordings, download the archive from https://doi.org/10.5281/zenodo.23066665,
   unzip it, and put its folders (`Figure 2`, `Figure 3`, `Figure 4`, `Supplemental Figure 1`,
   `test_data`) inside a folder named `data` next to the notebooks. Run notebook 01 (about
   2 minutes), then notebook 02.

Both notebooks were last run on all 26 Zenodo files (each checked against Zenodo's MD5 checksums),
and the tables in `results/` and the saved outputs in the notebooks come from that run.

## Data

Bieszczad and Gungor Aydin (2026), Zenodo, doi:10.5281/zenodo.23066665, CC-BY 4.0.
The recordings are not redistributed here.
