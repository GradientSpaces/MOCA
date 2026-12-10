# Notice

MOCA is released under the Apache License 2.0 (see `LICENSE.md`).

## Code this repository builds on

- **Rectified Point Flow** (Sun et al., NeurIPS 2025),
  https://github.com/GradientSpaces/Rectified-Point-Flow, Apache License 2.0.
  This repository started from its code base; the training entry point, the flow
  sampler, the data module and the evaluation metrics derive from it and have been
  modified.

## Third-party components that are not part of this repository

- **Hunyuan3D-2 ShapeVAE** (Tencent), https://github.com/Tencent-Hunyuan/Hunyuan3D-2.
  MOCA uses its shape VAE as a frozen fragment encoder. Neither its code nor its
  weights are included here or in the MOCA checkpoints; they are obtained from Tencent
  and are subject to the *Tencent Hunyuan 3D 2.0 Community License Agreement*, which
  restricts use to its defined Territory (it excludes the European Union, the United
  Kingdom and South Korea). Read that licence before use.

## Datasets

MOCA-Benchmark is built from Breaking Bad, Google Scanned Objects, Toys4K and
OmniObject3D. Each dataset keeps its own licence; see the dataset card for details.

The fragment meshes in `examples/` are taken from the Everyday subset of Breaking Bad
(Sellán et al., NeurIPS 2022 Datasets and Benchmarks, https://breaking-bad-dataset.github.io),
rescaled to metres and reposed. They are not covered by the Apache License of this
repository and remain under the terms of Breaking Bad and of its source models.
