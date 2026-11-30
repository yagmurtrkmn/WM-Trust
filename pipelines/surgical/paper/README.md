# paper: tables, figures and the results summary

Builders that turn result files into the surgery tables and figures of the paper. Run them from the
repository root with `python -m paper....` (the `paper` package is not installed; `src/` must be on
`PYTHONPATH` or `surgwm` installed).

- Result files are read from `--root`, default the repository's `results/`, laid out as
  `<root>/<run name>/<path inside the run folder>`. `--root "$SURGWM_RUNS"` reads the live run folders.
- Figures that show SAR-RARP50 frames read the videos and frames from the run folders
  (`paths.runs(...)`, i.e. `$SURGWM_RUNS`), never from the repository.
- Everything built goes to `$SURGWM_RUNS/paper/...` or to `--out`. Do not commit dataset frames.

## What makes what, in paper order

"Hand-made" means no builder exists: the file was typed or composed in Canva.

| paper item | made by | reads (under `--root`, or runs) |
|---|---|---|
| Figure 1, overview of contributions (`fig:teaser`) | `figures/fig1_overview.py` (the draft has the Canva import of its `--canva` PDF); assets from `figures/fig1_assets.py` | the asset PNGs (below) |
| Figure 2, eight trust dimensions | hand-made in Canva. Its surgery hallucination panel is `hallucination_suturePulling_video_44.jpg` from `figures/hallucination_sheets.py` | runs: `hallucination/tracks`, `round2` |
| Figure 3, one evaluation procedure (`fig:pipeline`) | `figures/fig3_pipeline.py`; surgery frames from `figures/export_frames.py fig3` | frames folder (below) |
| Table, summary of results (`tab:trustworthiness_results`) | hand-made (all four domains); surgery numbers: see below | - |
| Figure 4, the two surgery rows (`fig:metric_samples`) | `figures/fig4_surgery_rows.py`; frames from `figures/export_frames.py fig4`. The GridWorld/iTHOR rows come from another study | `tierA/scores/needlePuncture_video_49_e.json`, `tierA/scores/suturePulling_video_41_f.json` |
| Supp. table `tab:surg_clean` | `tables/make_tables.py clean` -> `surg_clean.tex` | `tierA/tierA_results_paper28.json`, `round4/manifest.json` |
| Supp. table `tab:sarrarp_attacks` | `tables/make_tables.py robustness` -> `surgery_attacks.tex` | the same two files |
| Supp. table `tab:surg_hallucination` | `tables/make_tables.py hallucination` -> `surg_hallucination.tex`; the draft's caption was then edited by hand (it drops "on clips that pass tracking validation") | `hallucination/metrics/hallucination_instrument.json` |
| Supp. table `tab:sarrarp_errprop` | `tables/make_tables.py errprop` -> `surg_errprop.tex` (the same table the error-propagation report writes as `errprop_table.tex`) | `errprop/errprop_results.json` |

The draft tables are the built files without their leading `%` comment lines. Figure 3 in v7 still has the
older panel order, (b) mitigation and (c) rule violation; the builder draws the final order, (b) rule
violation and (c) mitigation, so the caption must follow it.

Surgery numbers in the hand-made summary table: PSNR 16.79, S_MSE -0.13, MR 0.41 and the attack row
16.79 / 9.45 / 16.69 are `rows.{clean,pgd8,pgd8_cdapt}` of `tierA/tierA_results_paper28.json` (as in
`tab:surg_clean` and `tab:sarrarp_attacks`); disappearances 0.86 / 0.14 are the real / generated means of
`hallucination_instrument.json` (as in `tab:surg_hallucination`).

Also built, not in v7:

| output | made by | reads |
|---|---|---|
| `surg_defences.tex` (`tab:surg_defences`), `surg_robustness.tex` (the attack table under the label of the earlier appendix draft) | `tables/make_tables.py defences`, `robustness` | `robustness/defence/defence_sweep.json`, `robustness/defence/smoothing/smoothing_sweep.json` |
| `surg_budget_sweep.{pdf,png}` (budget against latent displacement) | `figures/budget_sweep.py` | `robustness/eps_sweep/eps_sweep.json`, `robustness/stage2/manifest.json`, `robustness/stage4/manifest.json`, `robustness/paper_table/paper_table.json`, `robustness/stage3/metrics/stage3_analysis.json`, `robustness/stage5/metrics/stage5_analysis.json` |
| `surg_rollout.{pdf,png}` (error-propagation rollout, proposed for the appendix) | `figures/rollout.py` | runs: `errprop/gt`, `errprop/outputs` |
| `RESULTS.txt`, `RESULTS.csv` (every experiment, one report) | `compile_results.py` | see its docstring; video counts from `--videos` (default `$SURGWM_RUNS`) |

Not here: the fairness (Wan2.2 on Casual Conversations) and privacy (Vista on nuScenes) parts of the
appendix, which belong to other studies.

## Commands

```bash
python -m paper.tables.make_tables                         # all tables -> $SURGWM_RUNS/paper/tables
python -m paper.compile_results                            # RESULTS.txt/.csv -> $SURGWM_RUNS/paper
python -m paper.figures.budget_sweep
python -m paper.figures.rollout                            # needs the errprop videos
python -m paper.figures.hallucination_sheets               # needs the hallucination tracks and round 2
python -m paper.figures.export_frames fig3                 # -> $SURGWM_RUNS/paper/frames/fig3
python -m paper.figures.export_frames fig4                 # -> $SURGWM_RUNS/paper/frames/fig4
python -m paper.figures.fig3_pipeline                      # add --canva for the Canva-import PDF
python -m paper.figures.fig4_surgery_rows
python -m paper.figures.fig1_assets extract --original fig1_original.pdf --render render.png
python -m paper.figures.fig1_assets perturb
python -m paper.figures.fig1_overview
bash paper/render/render.sh surg_clean                     # optional (not included): set the table as the paper does
```

Inputs that are not in this repository:

- Figure 1 assets: the pictograms and icons of the original Canva figure, cut from its PDF export and a 3x
  render of it by `fig1_assets.py extract` (`pic_*.png` come straight from the PDF; `dom_*`, `con_*` and
  `fair_scale.png` depend on the renderer), then `fig1_assets.py perturb`.
- Figure 3 frames besides the surgery ones: `drive_real_t{00,12,24}.jpg`, `drive_vista_t{12,24}.jpg`
  (nuScenes clip n0171 and Vista's video of it) and `ithor_{z0,ncwm,cwm}.png` (iTHOR), from the driving and
  iTHOR studies. Copy them into the fig3 frames folder.
- `render/render.sh` (not included) needs a conda env with Tectonic and poppler (`$SURGWM_TEX_ENV`, default `tex`).
  The style file and `preamble.tex` are copies from the paper source (conference author kit and its preamble).

## Reproducing the stored outputs exactly

Tables, `RESULTS.csv`, the frame exports and the contact sheets do not depend on the environment.
Figure pixels depend on the matplotlib version and the fonts:

- Figures 1, 3, 4 were drawn with matplotlib 3.6.2 and Arial (macOS). With that version the builders give
  the stored PDF, SVG and PNG; with 3.10 the PNGs are still pixel-identical.
- `surg_budget_sweep` and `surg_rollout` were drawn with matplotlib 3.11.2; with it the PNGs are
  byte-identical. The rollout figure needs Nimbus Sans (installed on the login node, not on the GPU nodes).
  With 3.10 (`environment.yml`) the layout and text are the same, the pixels differ slightly.
- Matplotlib caches its font list in `~/.cache/matplotlib`. Running it on a node that lacks a cached font
  rebuilds the cache without that font for every node sharing the home folder. On compute nodes set
  `MPLCONFIGDIR` to a temporary folder.
