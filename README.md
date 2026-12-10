<div align="center">

<h1 align="center"><a href="docs/assets/images/AGD-Pruner.png"><img src="docs/assets/images/AGD-Pruner-heading.svg" alt="AGD-Pruner" width="800"></a></h1>

### AGD-Pruner: Action-Gradient-Distilled Visual Token Pruning for Vision-Language-Action Models

**AAAI 2027** &nbsp; | &nbsp; Accepted on **December 1, 2026**

Xing Lan<sup>1,2,3,4</sup>, Huiming He<sup>1,2</sup>, Weifan Guan<sup>2</sup>, Feiliang Ren<sup>1</sup>,<br>
Tong Ning<sup>5</sup>, Yuanguo Bi<sup>1</sup>, Peisong Wang<sup>2</sup>, [Qinghao Hu](https://ia.cas.cn/rcdw/fyjy/202404/t20240422_7129842.html)<sup>2,6,*</sup>

<p align="center">
  <img src="docs/assets/institutions/emblems-6.png" alt="Emblems of Northeastern University, Institute of Automation (CAS), Nanjing University, Jilin University, Nanjing University of Science and Technology, and AiRiA" width="372">
</p>

<sup>1</sup> School of Computer Science and Engineering, Northeastern University<br>
<sup>2</sup> Institute of Automation, Chinese Academy of Sciences<br>
<sup>3</sup> State Key Lab. of Novel Software Technology, Nanjing University<br>
<sup>4</sup> Key Laboratory of Symbolic Computation and Knowledge Engineering of Ministry of Education, Jilin University<br>
<sup>5</sup> Nanjing University of Science and Technology<br>
<sup>6</sup> AiRiA<br>
<sup>*</sup> Corresponding author: [Qinghao Hu](https://ia.cas.cn/rcdw/fyjy/202404/t20240422_7129842.html)

<sub>This work was done during Huiming He&rsquo;s internship at CASIA.</sub>

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027%20Accepted-25734d?style=flat-square)](https://aaai.org/conference/aaai/aaai-27/)
[![Project Page](https://img.shields.io/badge/Project-Page-2468ba?style=flat-square)](https://hehuiming123.github.io/AGD-Pruner/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b53147?style=flat-square)](docs/assets/AGD-Pruner.pdf)
[![Code release](https://img.shields.io/badge/Initial%20Code-2026--07--26-586673?style=flat-square)](#news)

[Project Page](https://hehuiming123.github.io/AGD-Pruner/) &nbsp;·&nbsp; [Paper](docs/assets/AGD-Pruner.pdf) &nbsp;·&nbsp; [Demos](#demo-videos) &nbsp;·&nbsp; [BibTeX](#citation)

</div>

## 📣 News

- **[2026-12-01]** 🎉 **AGD-Pruner is accepted to AAAI 2027!**
- **[2026-07-26]** We released the **initial code**, lightweight 10K-frame ranker checkpoints, and rollout demonstrations. The current implementation remains this initial release; the publication update adds the accepted paper and project page without changing the model code.

## Overview

AGD-Pruner is a release of **Action-Gradient-Distilled Visual Token Pruning** for Vision-Language-Action policies. The repository follows an official-code-plus method-patch layout: each backbone folder contains the corresponding official project code, our AGD-Pruner implementation, launch scripts, and one released 10K-frame ranker checkpoint.

**Action importance, not just visual saliency.** We use a frozen VLA's action gradients as offline token-importance supervision and distill their ranking into a lightweight MLP. During deployment, the ranker selects action-relevant tokens **without online backpropagation**. View-adaptive allocation and spatial redundancy reduction preserve complementary visual evidence.

<p align="left"><a href="docs/assets/paper-figures/fig2.png"><img src="docs/assets/paper-figures/fig2.png" alt="Figure 2: Offline action-gradient supervision, token-ranker learning, and gradient-free pruning" width="1160"></a></p>

**Figure 2.** A frozen VLA supplies offline sensitivity labels from two action objectives. The ranker learns their fused token ordering and guides view-adaptive allocation and spatial redundancy reduction at inference.

## Layout

```text
AGD-Pruner/
  openvla-oft/          # official OpenVLA-OFT code + AGD-Pruner patch
  pi/                   # official OpenPI code + AGD-Pruner patch
  cogact/               # official CogACT code + AGD-Pruner patch
  agd_core/             # shared clean reference implementation
  figures/              # additional qualitative examples
  requirements/         # base and optional dependency lists
  scripts/              # environment and release-check scripts
  docs/                 # compact result notes
  weights/              # mirrored ranker checkpoints
  Code and Data Supplement/
                        # core AGD code only, no weights or data
```

Backbone-local AGD code is placed in:

```text
openvla-oft/agd_pruner/
pi/agd_pruner/
cogact/agd_pruner/
```

Each folder contains:

```text
agd_core/               # labels, sensitivity fusion, ranker, selector
<backbone_adapter>/     # backbone-specific adapter and pruned eval entry
implementation_*/       # experiment implementation used for the paper
weights/ranker_10k.pt   # lightweight ranker only, no base VLA weights
```

## Official Code Sources

The official backbone code is cloned from:

| Backbone | Official Repository |
| --- | --- |
| OpenVLA-OFT | `https://github.com/moojink/openvla-oft` |
| PI0.5 / OpenPI | `https://github.com/Physical-Intelligence/openpi.git` |
| CogACT | `https://github.com/microsoft/CogACT` |

The official repositories are included as code bases for reproduction. Large VLA checkpoints, datasets, simulator assets, logs, and generated labels are not included.

## Official Weight Download Paths

Download the base VLA checkpoints from their official public releases and place them under repository-relative folders. The paths below are examples used by the AGD launch scripts; they can be changed through the script arguments.

**OpenVLA-OFT**

Official OpenVLA-OFT LIBERO checkpoints are hosted on Hugging Face:

```text
https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial
https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-object
https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-goal
https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-10
```

Example:

```bash
huggingface-cli download moojink/openvla-7b-oft-finetuned-libero-10 \
  --local-dir openvla-oft/checkpoints/openvla_oft/libero_10
```

**PI0.5 / OpenPI**

Official OpenPI checkpoints are released through the OpenPI asset bucket:

```text
gs://openpi-assets/checkpoints/pi05_libero
gs://openpi-assets/checkpoints/pi05_droid
gs://openpi-assets/checkpoints/pi05_base
```

OpenPI can download these assets through its own `download.maybe_download` utility. Alternatively, copy them manually:

```bash
gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_libero \
  pi/checkpoints/pi05_libero
```

**CogACT**

The public CogACT checkpoint used for SIMPLER-style evaluation is hosted on Hugging Face:

```text
https://huggingface.co/CogACT/CogACT-Base
```

Example:

```bash
huggingface-cli download CogACT/CogACT-Base \
  --local-dir cogact/checkpoints/CogACT-Base
```

## Environment

Create a base AGD-Pruner environment:

```bash
cd AGD-Pruner
bash scripts/setup_env.sh
```

Install optional backbone-side dependencies when needed:

```bash
WITH_BACKBONE=openvla_oft bash scripts/setup_env.sh agd-openvla
WITH_BACKBONE=pi05 bash scripts/setup_env.sh agd-pi05
WITH_BACKBONE=cogact bash scripts/setup_env.sh agd-cogact
```

You can also use the conda environment file:

```bash
conda env create -f environment.yml
conda activate agd-pruner
```

For full benchmark evaluation, follow the official installation instructions in each backbone folder as well. The AGD scripts use repository-relative paths and do not require private absolute paths.

## Checkpoints and Datasets

Place downloaded assets under each backbone folder using relative paths.

**OpenVLA-OFT**

```text
openvla-oft/checkpoints/openvla_oft/
openvla-oft/data/modified_libero_rlds/
```

Useful public entries:

```text
moojink/openvla-7b-oft-finetuned-libero-spatial
moojink/openvla-7b-oft-finetuned-libero-object
moojink/openvla-7b-oft-finetuned-libero-goal
moojink/openvla-7b-oft-finetuned-libero-10
https://huggingface.co/datasets/openvla/modified_libero_rlds
```

**PI0.5 / OpenPI**

```text
pi/checkpoints/pi05_libero/
pi/data/modified_libero_lerobot/
```

Useful public entries:

```text
gs://openpi-assets/checkpoints/pi05_libero
gs://openpi-assets/checkpoints/pi05_droid
gs://openpi-assets/checkpoints/pi05_base
```

**CogACT**

```text
cogact/checkpoints/CogACT-Base/
cogact/data/fractal20220817_data/
```

Useful public entry:

```text
https://huggingface.co/CogACT/CogACT-Base
```

## Offline Label Generation

AGD-Pruner freezes the VLA policy and computes two token-level sensitivity signals on sampled demonstration frames:

```text
Self-Action Sensitivity      || d L_self / d z_i ||_2
Expert-Residual Sensitivity  || d L_res  / d z_i ||_2
Fused Label                  RN(self) + alpha * RN(residual)
```

Generate labels:

```bash
cd openvla-oft
bash scripts/agd_pruner/generate_labels.sh

cd ../pi
bash scripts/agd_pruner/generate_labels.sh

cd ../cogact
bash scripts/agd_pruner/generate_labels.sh
```

Defaults use 10K uniformly sampled frames and `alpha=1.0`. Override paths or frame counts with environment variables, for example:

```bash
NUM_FRAMES=10000 DATA_ROOT=data/modified_libero_rlds \
CHECKPOINT=checkpoints/openvla_oft/libero_all \
bash scripts/agd_pruner/generate_labels.sh
```

## Ranker Training

Train the lightweight ranker:

```bash
cd openvla-oft && bash scripts/agd_pruner/train_ranker.sh
cd ../pi      && bash scripts/agd_pruner/train_ranker.sh
cd ../cogact  && bash scripts/agd_pruner/train_ranker.sh
```

The default ranker is a 3-layer MLP. It uses token features, 2D position, camera id, language feature, and robot state. It is trained with pairwise ranking loss, because inference uses Top-K token ordering rather than absolute score regression.

Released 10K rankers are also embedded:

```text
openvla-oft/agd_pruner/weights/ranker_10k.pt
pi/agd_pruner/weights/ranker_10k.pt
cogact/agd_pruner/weights/ranker_10k.pt
```

## Pruned Inference

Run the default 70% pruning setting:

```bash
cd openvla-oft
PRUNE_RATE=0.70 bash scripts/agd_pruner/run_pruned_eval.sh

cd ../pi
PRUNE_RATE=0.70 bash scripts/agd_pruner/run_pruned_eval.sh

cd ../cogact
PRUNE_RATE=0.70 bash scripts/agd_pruner/run_pruned_eval.sh
```

For multi-view backbones, inference applies:

1. ranker prediction,
2. spatial redundancy reduction,
3. view-adaptive allocation,
4. physical token gathering.

For CogACT, which uses a single RGB view, view-adaptive allocation is omitted.

For PI0.5, retained prefix tokens keep their original prefix position ids, and action/suffix tokens keep the full unpruned prefix offset. This preserves RoPE coordinates while still shortening the physical prefix and KV computation.

## Results Snapshot

| Setting | Retention | Success | Latency | Speedup |
| --- | ---: | ---: | ---: | ---: |
| OpenVLA-OFT on LIBERO | 30% tokens | 95.2% | 130.4 ms | 1.56x |
| PI0.5 on LIBERO | 30% tokens | 96.2% | 105.8 ms | 1.30x |
| CogACT VM on SIMPLER | 30% tokens | 81.4% | 133.9 ms | 1.30x |
| CogACT VA on SIMPLER | 30% tokens | 63.0% | 127.0 ms | 1.32x |
| Real Franka robot | 30% tokens | baseline-level | 329.3 ms | 1.35x |

For the real Franka robot, latency is GPU-synchronized **end-to-end inference time**, including preprocessing, visual encoding, token ranking and selection, token gathering, model inference, and output post-processing; network communication and physical robot execution are excluded. AGD-Pruner reduces latency from **444.6 ms to 329.3 ms** at 70% visual-token pruning. Both settings achieve **105/120** successful trials across 12 language-conditioned tasks in four categories.

## Demo Videos

The GIF previews below show pruned rollout demos. Click any preview to open the corresponding MP4.

### LIBERO Task Suites

<table>
  <tr>
    <th>LIBERO Spatial</th>
    <th>LIBERO Object</th>
    <th>LIBERO Goal</th>
    <th>LIBERO 10</th>
  </tr>
  <tr>
    <td><a href="demo_videos/libero/LIBERO%20Spatial.mp4"><img src="demo_videos/libero/LIBERO%20Spatial.gif" alt="LIBERO Spatial" width="280"></a></td>
    <td><a href="demo_videos/libero/LIBERO%20Object.mp4"><img src="demo_videos/libero/LIBERO%20Object.gif" alt="LIBERO Object" width="280"></a></td>
    <td><a href="demo_videos/libero/LIBERO%20Goal.mp4"><img src="demo_videos/libero/LIBERO%20Goal.gif" alt="LIBERO Goal" width="280"></a></td>
    <td><a href="demo_videos/libero/LIBERO%2010.mp4"><img src="demo_videos/libero/LIBERO%2010.gif" alt="LIBERO 10" width="280"></a></td>
  </tr>
</table>

### SIMPLER Tasks

<table>
  <tr>
    <th>Pick Coke Can</th>
    <th>Move Near</th>
    <th>Open Close Drawer</th>
    <th>Open Top Drawer and Place Apple</th>
  </tr>
  <tr>
    <td><a href="demo_videos/simpler/Pick%20Coke%20Can.mp4"><img src="demo_videos/simpler/Pick%20Coke%20Can.gif" alt="Pick Coke Can" width="280"></a></td>
    <td><a href="demo_videos/simpler/Move%20Near.mp4"><img src="demo_videos/simpler/Move%20Near.gif" alt="Move Near" width="280"></a></td>
    <td><a href="demo_videos/simpler/Open%20Close%20Drawer.mp4"><img src="demo_videos/simpler/Open%20Close%20Drawer.gif" alt="Open Close Drawer" width="280"></a></td>
    <td><a href="demo_videos/simpler/Open%20Top%20Drawer%20and%20Place%20Apple.mp4"><img src="demo_videos/simpler/Open%20Top%20Drawer%20and%20Place%20Apple.gif" alt="Open Top Drawer and Place Apple" width="280"></a></td>
  </tr>
</table>

### Franka Tasks

<table>
  <tr>
    <th>Clear green set</th>
    <th>Put banana in blue bowl</th>
    <th>Place blue bowl on blue plate</th>
    <th>Place blue cup on blue plate</th>
  </tr>
  <tr>
    <td><a href="demo_videos/franka/Clear%20green%20set.mp4"><img src="demo_videos/franka/Clear%20green%20set.gif" alt="Clear green set" width="300"></a></td>
    <td><a href="demo_videos/franka/Put%20banana%20in%20blue%20bowl.mp4"><img src="demo_videos/franka/Put%20banana%20in%20blue%20bowl.gif" alt="Put banana in blue bowl" width="300"></a></td>
    <td><a href="demo_videos/franka/Place%20blue%20bowl%20on%20blue%20plate.mp4"><img src="demo_videos/franka/Place%20blue%20bowl%20on%20blue%20plate.gif" alt="Place blue bowl on blue plate" width="300"></a></td>
    <td><a href="demo_videos/franka/Place%20blue%20cup%20on%20blue%20plate.mp4"><img src="demo_videos/franka/Place%20blue%20cup%20on%20blue%20plate.gif" alt="Place blue cup on blue plate" width="300"></a></td>
  </tr>
</table>

## Paper Figures

**Figure 1. Action consistency.** At matched pruning ratios, direct action-gradient selection yields lower action MSE than text attention, action attention, and random selection across all three backbones. The 90% masks show the retained evidence in both global and wrist views.

[![Figure 1: Action MSE and retained-token masks](docs/assets/paper-figures/fig1.png)](docs/assets/paper-figures/fig1.png)

**Figure 3. Supervision and loss ablations.** Fusing both gradients improves success over the stronger single signal by 0.3% to 0.5%. At 90% pruning, pairwise ranking reaches **89.3%**, compared with 85.5% for L1 and 82.4% for L2 regression.

[![Figure 3: Gradient supervision and loss-function ablations](docs/assets/paper-figures/fig3.png)](docs/assets/paper-figures/fig3.png)

**Figure 4. Taylor agreement and exact removal.** Fused scores have a Spearman correlation of **0.821** with directional Taylor scores. At 70% pruning, fused labels and the ranker retain **91.3%** and **89.8%** of the oracle Top-K importance from single-token removal, versus 88.7% for directional Taylor.

[![Figure 4: Taylor rank agreement and oracle importance retention](docs/assets/paper-figures/fig4.png)](docs/assets/paper-figures/fig4.png)

**Figure 5. Long-horizon rollouts.** In LIBERO at 90% pruning, the masks shift from object and target context toward gripper contact. The Franka **Clear green set** rollout shows observations and retained-token masks from the external and wrist cameras.

[![Figure 5: LIBERO and Franka retained-token visualizations](docs/assets/paper-figures/fig5.png)](docs/assets/paper-figures/fig5.png)

**Figure 6. Offline label scale.** At 90% pruning, increasing the label pool from 2K to 10K frames raises success from **87.8% to 89.3%**; larger pools add little. The 10K setting takes 38 minutes for ranker training on one GPU and 104 minutes for label generation on four GPUs.

[![Figure 6: Ranker training time and label generation time across label scales](docs/assets/paper-figures/fig6.png)](docs/assets/paper-figures/fig6.png)

## Backbone-Specific Notes

Detailed instructions are provided in:

```text
openvla-oft/AGD_PRUNER.md
pi/AGD_PRUNER.md
cogact/AGD_PRUNER.md
```

## Citation

If AGD-Pruner supports your research, please cite our paper:

```bibtex
@inproceedings{lan2027AGD-Pruner,
  title={AGD-Pruner: Action-Gradient-Distilled Visual Token Pruning for Vision-Language-Action Models},
  author={Xing Lan and Huiming He and Weifan Guan and Feiliang Ren and Tong Ning and Yuanguo Bi and Peisong Wang and Qinghao Hu},
  booktitle={AAAI},
  year={2027},
  url={https://hehuiming123.github.io/AGD-Pruner/}
}
```

## Acknowledgments

Our implementation builds on [OpenVLA-OFT](https://github.com/moojink/openvla-oft), [OpenPI](https://github.com/Physical-Intelligence/openpi), and [CogACT](https://github.com/microsoft/CogACT). The project-page presentation is inspired by [VLANeXt](https://dravenalg.github.io/projects/VLANeXt/).
