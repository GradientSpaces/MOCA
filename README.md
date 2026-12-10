# MOCA: Multi-Object Clustering and Assembly with Rectified Point Flow

[Nicolas Dickenmann](https://nicolasdickenmann.com)<sup>1,†</sup>,
[Tao Sun](https://taosun.io)<sup>2</sup>,
[Martin JJ. Bucher](https://www.mnbucher.com)<sup>2</sup>,
[Jing Zhang](https://jingz6676.github.io/)<sup>3</sup>,
[Iro Armeni](https://ir0.github.io)<sup>2</sup>

<sup>1</sup>ETH Zurich, <sup>2</sup>Stanford University, <sup>3</sup>New York University
&nbsp; <sup>†</sup>Work done while at Stanford.

[Paper](https://arxiv.org/abs/2612.13582) |
[Project page](https://moca-assembly.github.io/) |
[Model](https://huggingface.co/gradient-spaces/MOCA) |
[MOCA-Benchmark data](https://huggingface.co/datasets/gradient-spaces/MOCA)

<p align="center">
  <img src="assets/teaser.webp" width="100%"
       alt="From left to right: the input fragments of several objects, the result of the two-stage pipeline 3DPGS to TORA, the result of MOCA, and a bar chart of part accuracy on six-object collections.">
</p>

**_TL;DR:_** *Given a pile of mixed fragments from an unknown number of broken objects,
MOCA groups the fragments into objects and assembles each object, in a single pass and
without any anchor fragment.*

MOCA takes the fragments alone: each one centred and randomly rotated, with no object
count, no membership and no reference pose. It returns a rigid pose for every fragment
and a grouping of the fragments into objects. A frozen shape VAE encodes each fragment
into a number of tokens that grows with its surface area, a rectified point flow
transports the tokens of all fragments jointly, and a same-object head on the same
backbone yields the grouping.

<p align="center">
  <img src="assets/method.webp" width="100%"
       alt="Overview of MOCA: a frozen ShapeVAE encodes each fragment into tokens, DiT blocks transport the tokens of all fragments jointly, and structural heads predict the same-object affinity that is clustered into objects.">
</p>

This repository contains the training and evaluation code of the MOCA model and the
evaluation protocol of MOCA-Benchmark. It builds on
[Rectified Point Flow](https://github.com/GradientSpaces/Rectified-Point-Flow).

## Qualitative results

<p align="center">
  <img src="assets/qualitative_1.webp" width="100%"
       alt="Rotating view of a six-object collection: input fragments, 3DPGS to TORA, MOCA, and ground truth.">
</p>

Six-object Everyday collections. The input is every fragment centred at the origin in a
random orientation, overlaid. 3DPGS (retrained) → TORA is given the object count and one
anchor per object; MOCA receives the mixed fragments alone. Each fragment keeps one
colour across the columns, and groups are moved apart for display.

<details>
<summary>More examples</summary>
<p align="center">
  <img src="assets/qualitative_2.webp" width="100%"
       alt="Rotating view of a second six-object collection: input fragments, 3DPGS to TORA, MOCA, and ground truth.">
  <img src="assets/qualitative_3.webp" width="100%"
       alt="Rotating view of a third six-object collection: input fragments, 3DPGS to TORA, MOCA, and ground truth.">
</p>
</details>

## Setup

```bash
git clone https://github.com/GradientSpaces/MOCA.git moca && cd moca
conda create -n moca python=3.10 -y && conda activate moca
bash install.sh
```

The code is tested with Python 3.10, PyTorch 2.5.1 and CUDA 12.4. A CUDA GPU is
required (the flow model uses FlashAttention).

### Frozen ShapeVAE

MOCA encodes fragments with the shape VAE of
[Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2). Its code and weights are
not part of this repository or of the MOCA checkpoint:

```bash
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git third_party/Hunyuan3D-2
huggingface-cli download tencent/Hunyuan3D-2 hunyuan3d-vae-v2-0-withencoder/model.fp16.safetensors \
    --local-dir third_party/Hunyuan3D-2/weights
```

Only the VAE is imported, so the other Hunyuan3D-2 dependencies are not needed (tested
with commit `f8db630`). Hunyuan3D-2 is distributed under the Tencent Hunyuan 3D 2.0
Community License, which does not apply in the European Union, the United Kingdom and
South Korea; see [NOTICE.md](NOTICE.md).

### Checkpoint

`eval.py` downloads the released model to `weights/MOCA_base.ckpt` on first use. To
fetch it by hand:

```bash
huggingface-cli download gradient-spaces/MOCA MOCA_base.ckpt --local-dir weights
```

## Demo

`examples/` holds four collections from the qualitative results of the paper. Each is a
folder of 19 to 22 fragment meshes from six Breaking Bad objects, in random orientations
and in shuffled order. The demo needs the code, the checkpoint and the ShapeVAE, but not
the benchmark data:

```bash
python demo.py --input examples/collection_1 --output output/demo_1
```

It takes about 15 seconds on one GPU and writes:

| File | Content |
|---|---|
| `result.json` | for every fragment, its group and its rigid pose |
| `input.glb` | the fragments as given |
| `output.glb` | the fragments at their predicted poses; MOCA assembles all objects on one spot |
| `output_spread.glb` | the same, with the predicted objects moved apart on a floor |
| `preview.png` | the three GLB scenes rendered side by side |

The GLB files open in any 3D viewer. Every fragment has its own colour, the same in all
files and the same as in the figures of the paper, so a fragment can be followed from
the input to its place in the assembled object.

A pose `(R, t)` in `result.json` maps a vertex `v` of the input mesh to `v @ R.T + t`.
`--seed` changes the sampling noise; on these examples a small chip occasionally ends up
in a group of its own.

The true grouping and poses are in `examples/ground_truth/` (same pose convention; the
demo does not read them).

**Your own fragments.** Pass a folder with one mesh file per fragment (PLY, OBJ, STL, GLB
or OFF) in metres, or set `--unit-scale`. No object count, grouping or reference pose is
needed, and the placement of the fragments in the files does not matter.

## Data

MOCA-Benchmark composes fractured objects from Breaking Bad (Everyday), Google
Scanned Objects (GSO), Toys4K and OmniObject3D into metric-scale collections. Training
and evaluation read precomputed surface samples, not the meshes:

```bash
huggingface-cli download gradient-spaces/MOCA --repo-type dataset --local-dir <data_root>
```

```
<data_root>/
├── everyday_real_world_sizes.csv          metric size of every object
├── hunyuan_area_cache/
│   └── everyday_part_areas.npz            surface area per fragment
├── surface_cache/
│   └── everyday_surface_cache.h5          surface samples and the train/val split
└── ... the same three files for gso, toys4k and omniobject3d
```

| Dataset | Surface cache |
|---|---|
| everyday | 6.9 GB |
| gso | 12.2 GB |
| toys4k | 23.0 GB |
| omniobject3d | 51.8 GB |

Everyday alone is enough for the main evaluation. To add your own dataset, see
[dataset_process/README.md](dataset_process/README.md).

## Evaluation

```bash
# Six-object Everyday collections (Table 2 of the paper)
python eval.py --data-root <data_root> --output-dir output/everyday_k6

# with the oracle-grouping control row ("GT -> Ours")
python eval.py --data-root <data_root> --output-dir output/everyday_k6 --rows moca,oracle

# single-object assembly (Table 3)
python eval.py --data-root <data_root> --output-dir output/everyday_k1 --objects-per-collection 1

# another dataset, ten objects per collection, PLY files of the first five collections
python eval.py --data-root <data_root> --dataset gso --objects-per-collection 10 \
    --output-dir output/gso_k10 --export-ply 5
```

By default 1,000 collections are composed from the validation split with seed 0 and
cached in `<output-dir>/collections.pt`; every later run on that folder scores the same
inputs. Each row writes `summary.json`, `per_object.csv`, `per_collection.csv` and
`results.pt` (poses and groupings) to `<output-dir>/<row>/`. Sampling 1,000 six-object
collections takes about 20 minutes on an RTX 4090 and peaks at about 5 GB of GPU memory.

The paper reports, on 1,000 six-object Everyday collections:

| Row | ARI | JPA (%) | PA (%) | CD (x1e-3, median) | RE (deg) |
|---|---|---|---|---|---|
| `moca` | 0.92 | 85.4 | 88.2 | 0.04 | 19.3 |
| `oracle` | 1.00 | 90.4 | 90.4 | 0.03 | 17.6 |

### Reproducing the numbers

- Run on a GPU. The rotation and translation errors use ICP, which converges slightly
  differently on CPU.
- `--max-points-per-batch` is part of the collection composition. Keep the default to
  obtain the same collections.
- Table 3 of the paper reports the mean CD over objects (`CD_mean` in `summary.json`);
  Table 2 reports the median (`CD_median`).
- Collections beyond ten objects need a larger fragment limit, for example
  `--max-parts 650 --max-points-per-batch 200000` for 100 objects.

### Metrics

All assembly metrics are computed per object on a 5,000-point surface sample, in the
object's own frame (unit longest dimension), and averaged over objects. Since a method
without an anchor may place an object anywhere, each predicted object is first moved
rigidly so that its largest fragment coincides with its ground-truth pose.

| Metric | Meaning |
|---|---|
| PA | part accuracy: fragments within a Chamfer distance of 0.01 of their true placement |
| CD | Chamfer distance of the assembled object |
| RE, TE | rotation (degrees) and translation error per fragment |
| ARI | adjusted Rand index of the predicted grouping |
| JPA | joint part accuracy: a fragment counts only if it is placed correctly *and* its predicted group is matched to its object (fragment-set IoU > 0.5) |
| ORQ | object recovery quality: panoptic quality with JPA as the quality term |

Pose convention: a fragment's assembled points are `x_input @ R.T + t`. In `results.pt`,
`R_raw`, `t_raw` are the model's output and `R`, `t` the poses after the alignment used
for scoring; `labels` is the predicted group of every fragment.

## Training

```bash
python train.py data_root=<data_root> experiment_name=<name>
```

[config/MOCA_main.yaml](config/MOCA_main.yaml) with the files in `config/model`,
`config/data` and `config/trainer` holds the settings of the paper model. The paper run
used four NVIDIA H200 GPUs:

```bash
python train.py data_root=<data_root> experiment_name=<name> \
    trainer.accelerator=gpu trainer.devices=4 data.num_workers=11 data.prefetch_factor=4
```

It trained at a constant learning rate of 2.5e-4 with a budget of 100,000 tokens per GPU
and batch; the released checkpoint is epoch 275 (371k steps). On smaller GPUs, lower
`data.scene_composition.max_points_per_batch`.

- Checkpoints and logs go to `output/<experiment_name>`. Re-running the same command
  resumes from `last.ckpt`.
- To fine-tune from released weights with a fresh optimizer, pass
  `init_ckpt=weights/MOCA_base.ckpt`.
- Logging uses Weights & Biases; set `loggers.wandb.entity` and `loggers.wandb.project`.
- Any config value can be overridden on the command line (Hydra syntax).

## Configuring the model

| What | Where | Paper setting |
|---|---|---|
| Objects per collection (training) | `data.scene_composition.min_objects`, `max_objects` | 1 to 10 |
| Fragments per collection | `data.max_parts` | at most 100 |
| Fragments per object | `data.min_parts` | at least 2 |
| Tokens per fragment | `data.hunyuan_latents_per_m2`, `data.hunyuan_min_latents_per_part`, `data.hunyuan_max_latents_per_part` | 10,000 per m², clamped to [192, 512] |
| Tokens per batch (memory) | `data.scene_composition.max_points_per_batch` | 100,000 per GPU |
| Target resting pose | `data.stable_poses.*` | most stable face, alternatives within 5° accepted |
| Pose invariance of the loss | `model.unified_training.pose_invariance` | `yaw` |
| Structural heads | `model.structural_heads.*` | contact, adjacency, same-object; weight 0.01 each |
| Sampling steps | `model.inference_sampling_steps`, `eval.py --sampling-steps` | 50 (Euler) |
| Grouping threshold | `eval.py --group-threshold` | 0.7 |
| Datasets | `data.dataset_names` | everyday, gso, toys4k, omniobject3d |

Remarks:

- **Number of objects and fragments.** The model has no fixed capacity: the object count
  is never an input, and the token count follows the fragments. At evaluation, set
  `--objects-per-collection` freely and raise `--max-parts` with it.
- **Tokens per fragment.** A fragment cannot receive more tokens than it has surface
  samples; the released surface caches hold at least 2,048 samples per fragment.
  Changing the sampling settings (`data.surface_*`) requires rebuilding the caches.
- **Initial layout.** The input layout is fixed by the task: every fragment is centred
  and randomly rotated, so no layout information reaches the model. The *target* layout
  is set by `data.scene_composition.layout`: the paper model assembles all objects on
  one spot (`enabled: false`) and the predicted groups are separated afterwards
  (`moca/eval/layout.py`, used by `--export-ply`). The option `enabled: true` places
  the assembled objects apart in the target instead; it was not used for the paper
  model and is untested with the anchor-free objective.
- **Metric scale.** Object sizes come from `<dataset>_real_world_sizes.csv`. Each
  collection is normalised by one scale, which is also given to the model as
  conditioning together with each fragment's surface area.

## Repository layout

```
train.py, eval.py           entry points
demo.py                     MOCA on a folder of fragment meshes
examples/                   four example collections and their ground truth
assets/                     figures of this README
config/                     Hydra configs (MOCA_main.yaml and its groups)
moca/modeling.py            the MOCA model: flow objective, sampling, validation
moca/modeling_base.py       structural heads, their losses, optimiser
moca/flow_model/            the transformer
moca/encoder/               wrapper around the frozen ShapeVAE
moca/data/                  datasets, collection composition, resting poses
moca/eval/                  metrics, benchmark protocol, PLY export, preview rendering
scripts/                    cache builders
dataset_process/            adding a dataset
tests/                      unit tests (pytest tests)
```

## Citation

```bibtex
@article{dickenmann2026moca,
  title   = {MOCA: Multi-Object Clustering and Assembly with Rectified Point Flow},
  author  = {Dickenmann, Nicolas and Sun, Tao and Bucher, Martin JJ. and Zhang, Jing and Armeni, Iro},
  journal = {arXiv preprint arXiv:2612.13582},
  year    = {2026}
}
```

## Acknowledgements and license

This code builds on [Rectified Point Flow](https://github.com/GradientSpaces/Rectified-Point-Flow)
and uses the ShapeVAE of [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2).
MOCA is released under the Apache License 2.0; see [LICENSE.md](LICENSE.md) and
[NOTICE.md](NOTICE.md) for third-party terms.
