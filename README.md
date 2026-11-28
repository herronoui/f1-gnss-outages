# Coasting Through the Dark: GNSS Outages at Formula 1 Speed

AA 272 (Global Positioning Systems, Stanford, Fall 2026) final project.

**Question.** Can a turn-aware motion model reduce GNSS positioning error during signal outages
compared with a constant-velocity model, and how does the answer change as the outage grows
from 0.5 to 10 s?

**Approach.** Raw F1 live-timing positions (OpenF1, the stream FastF1 wraps) are smoothed and
validated against the car's independent Speed channel to give a reference path that is the exact
truth inside a simulation. Pseudoranges and Doppler are simulated from a 24-satellite GPS
constellation with a receiver clock and time-correlated plus white errors. One tightly coupled EKF
runs with six motion models (CV, CA, CTRV, CTRA, physics-constrained CTRA-P, and a lap prior),
tuned by innovation likelihood on two training tracks and evaluated on four held-out tracks.

**Headline results (test tracks, 2,895 paired outage onsets per model).**

| Gap | CV | CTRA-P | Lap prior |
|-----|----|--------|-----------|
| 1 s | 7.3 m | 3.2 m | 1.6 m |
| 5 s | 140 m | 122 m | 4.3 m |
| 10 s | 383 m | 376 m | 6.6 m |

## Repository layout

| Path | Contents |
|------|----------|
| `src/load_openf1.py` | downloads raw position and car-data samples to `data/` |
| `src/truth.py` | smoothing-spline reference paths and synthetic off-model manoeuvres |
| `src/gnss.py` | constellation, pseudorange/Doppler simulator, clock model, WLS fix |
| `src/models.py` | CV, CA, CTRV, CTRA, CTRA-P and lap-prior motion models |
| `src/ekf.py` | tightly coupled EKF, open-loop prediction, extended RTS smoother, metrics |
| `src/tuning.py` | innovation-likelihood tuning on the training tracks |
| `src/experiments.py` | outage sweep, ablation, partial sky, gap bridging, off-model, case studies |
| `src/figures.py`, `src/diagrams.py` | all paper figures (Times New Roman, print size) |
| `src/slide_figs.py`, `src/animate.py`, `src/deck_embeds.py` | presentation figures, GIF and animated chart embeds |
| `results/` | cached experiment outputs (`*.npy`) and `summary.json` with every reported number |
| `figures/` | generated figures (PDF for the paper, PNG previews) |
| `paper/` | ION-format paper (`main.tex`, `IONconf.cls`, `refs.bib`, figures) |
| `report/` | earlier two-column version of the report |
| `presentation/` | speaker script and animated chart embeds |

## Reproduce

```bash
pip install -r requirements.txt
python src/load_openf1.py          # fastest 2023 qualifying lap, six tracks -> data/
python src/load_openf1.py --ref    # a different driver's fastest lap (lap-prior map)
python src/tuning.py               # process-noise tuning on Silverstone and Suzuka
python src/experiments.py all      # all experiments -> results/
python src/figures.py && python src/diagrams.py   # figures + results/summary.json
```

The cached `results/` let `figures.py` run without re-running the experiments.
