# Paper, figures and reproduction

[arXiv preprint](https://arxiv.org/abs/2612.12694) · [Archived English submission PDF](paper_template.pdf) · [Chinese translation](Goal2View-zh.pdf) · [Project overview](../README.md)

The archived English PDF corresponds to Overleaf revision `96f1b450874b2bac5600c77180164918603f1c7d`, submission 640. The English and Chinese sources share the figure assets, bibliography and layout template. [File checksums](SHA256SUMS)

## Check the reported results

From the repository root, run the following with Python and NumPy installed:

```sh
python paper/data/table1-uncertainty.py
```

The script uses the saved episode scores to regenerate the Table I building-level totals and uncertainty estimates in `paper/data/`. The building bootstrap uses 10,000 resamples. Its HSSD success rate includes all 1,248 episodes, while SPL uses the 1,217 episodes with a finite, positive reference distance. Both MP3D metrics use all 2,195 episodes.

| Paper item | Evidence |
| --- | --- |
| Figure 1 · planning and recovery | [MP3D episode 182](data/fig1-method-example.json) and its [video walkthrough](../media/goal2view-demo.mp4). The episode number is Habitat's runtime ID. |
| Figure 2 · policy trajectories | [MP3D episode 37](data/qualitative-trajectories.json) and [render settings](data/qualitative-rendering.json). |
| Table I · independent policies | [Full summary](data/full-summary.csv), [building totals](data/table1-building-totals.csv) and [uncertainty estimates](data/table1-uncertainty.csv). |
| Table II · additional HSSD buildings | [Frozen protocol](data/additional-hssd-protocol.json) and [episode scores](data/additional-hssd-episodes.csv) for 135 tasks across five buildings. |
| Table III · candidate geometry | [Common-controller comparison](../mesh_semantic_nav/experiments/paper-baselines-20261126/known-category-factor-v1) with a shared candidate cap. |
| Figure 3 · route efficiency | [Per-episode lengths](data/episode-path-lengths.csv) and [paired summaries](data/paired-path-lengths.csv). Each pair uses episodes solved by both policies. |
| Figure 4 · component ablation | [Paired effects](data/transfer-ablation-paired-effects.json) with a fixed candidate pool. |
| Figure 5 · external policies | [Plot data](data/fig5-plot-data.csv), [episode-level outcomes](data/hybrid-episodes.csv) and [frozen protocol](data/hybrid-protocol.json). |

## Run the simulator experiments

The [policy entry point](../mesh_semantic_nav/experiments/paper-baselines-20261126/final-stop-height-v1/run.py) and the [independent](data/full-protocol.json) and [integration](data/hybrid-protocol.json) protocols record the evaluated settings. Full simulation requires Habitat-Sim/Lab 0.2.5, separately obtained scene assets and, for learned baselines, the corresponding upstream code and weights. The frozen experiment scripts retain lab-specific paths. Configure those paths for your installation and obtain datasets and weights under their respective terms. Replaying the visual handoff experiments also requires the native action traces and candidate caches referenced in the protocol.

## Build the manuscript

From this directory, use a TeX distribution with `latexmk`. The Chinese translation uses XeLaTeX and can be built with the Fandol fonts included in TeX Live.

```sh
latexmk -pdf paper_template.tex
latexmk -xelatex Goal2View-zh.tex
```
