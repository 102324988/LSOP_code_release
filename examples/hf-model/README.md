---
license: mit
library_name: pytorch
tags:
  - multi-view-stereo
  - 3d-reconstruction
---

# LSOP matched radial reconstruction heads

The two seed-7 heads predict a 96-bin radial profile or a six-layer depth representation from the same frozen D8 conditioner. The reconstruction entry point uses calibrated RGB and masks, with joint stereo as its default. The matched heads are experimental ranking features, and their geometry outcomes are reported against the geometry-only policy.

- [Paper](https://arxiv.org/abs/2608.23206)
- [Code, checkpoint digests and instructions](https://github.com/102324988/LSOP_code_release/releases/tag/v1.2.0)
- [Checkpoint files](https://github.com/102324988/LSOP_code_release/tree/v1.2.0/weights)
