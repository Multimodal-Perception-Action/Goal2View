# Goal2View

**Planning Reachable Views for Object-Goal Navigation**

[arXiv preprint](https://arxiv.org/abs/2612.12694) · [Watch the demo](#navigation-demo) · [Evaluation data](paper/data) · [Paper and reproduction guide](paper/README.md)

A robot asked to find a table can know where every table is and still stop with the target at the edge of the camera image. Goal2View plans over pairs of object instances and reachable viewing positions. Given an instance-annotated 3D mesh and a navigation mesh, it weighs a better view against the extra distance needed to get there.

## Navigation demo

https://github.com/user-attachments/assets/046758cc-05d5-4d1d-a6e7-a41dae38401c

[Download the MP4](media/goal2view-demo.mp4?raw=1) · 36 seconds · Captured in Habitat

In the **Figure 1** episode, the shortest route leads to a view whose table falls outside the central image window. Goal2View chooses a second table for an additional **1.30 m of planned travel**. At step 160 it replaces the approach stance for that same table and issues `STOP` at step 170. The video shows the predicted views, the executed route and the agent's camera. [Episode record](paper/data/fig1-method-example.json)

## How it works

1. **Construct reachable views.** Associate object surfaces with nearby, visible standing positions on connected walkable surfaces, including positions at other elevations.
2. **Choose an approach.** Start with the shortest feasible route. If the predicted target framing is poor, consider alternatives within a bounded detour.
3. **Recover during execution.** Follow the surface route. When an approach stalls, the agent can retry with finer tracking or select a different stance and replan from its current position.

## Results

Independent Goal2View policy on ObjectNav validation episodes with **known annotated geometry**. SR is success rate. SPL is success weighted by path length.

| Dataset | Successful episodes | SR | SPL |
| --- | ---: | ---: | ---: |
| HSSD | 1,159 / 1,248 | 92.87% | 0.7040 |
| Matterport3D | 1,947 / 2,195 | 88.70% | 0.7055 |

HSSD SPL uses the 1,217 episodes with a finite, positive reference distance. All 2,195 MP3D episodes contribute to both metrics. [Table I data](paper/data/full-summary.csv)

Against each of eight independent baselines on both datasets, Goal2View traveled less far on average on the episodes **both policies solved**. The matching episode set is specific to each baseline. When integrated with those eight external policies, Goal2View improved SR in all 16 comparisons and SPL in 15. [Paired path lengths](paper/data/paired-path-lengths.csv) · [Integration results](paper/data/fig5-plot-data.csv)

## Explore the implementation

| Start here | What you will find |
| --- | --- |
| [Candidate and route planning](mesh_semantic_nav/experiments/paper-baselines-20261126/final-stop-height-v1/frozen_nav.py) | Builds the route to a reachable candidate. |
| [View selection and recovery](mesh_semantic_nav/experiments/paper-baselines-20261126/final-stop-height-v1/frozen_policy.py) | Compares framing and travel, retries a stalled approach and replaces failed stances. |
| [Policy execution and stopping](mesh_semantic_nav/experiments/paper-baselines-20261126/final-stop-height-v1/run.py) | Runs the frozen policy and records episode outcomes. |
| [External policies](mesh_semantic_nav/experiments/paper-baselines-20261126/fig5-native) | Handoff implementation and protocol for the visual policies. |
| [Reproduction guide](paper/README.md) | Recompute a table from saved scores, locate each figure's inputs or compile the paper. |

Some filenames and result tables retain the project's earlier name, `DualStance`.

## Citation

```bibtex
@article{kang2026goal2view,
  title   = {{Goal2View}: Planning Reachable Views for Object-Goal Navigation},
  author  = {Kang, Zejian and Li, Jingxuan and Chen, Zekai and Shen, Boyang
             and Ma, Mingyu and Zheng, Kai and Huang, Xiangru},
  journal = {arXiv preprint arXiv:2612.12694},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.12694}
}
```
