# Third-party code

This repository includes code adapted from the projects below. Files that came from these projects keep their
original copyright notices and licenses. The rest of the code is released under the terms in [LICENSE](LICENSE).

| Path in this repository | Based on | License |
| --- | --- | --- |
| `goal/` | [GOAL](https://github.com/otaheri/GOAL) (Taheri et al., CVPR 2022) | GOAL's non-commercial research license; see [LICENSE](LICENSE) |
| `dataset/flex/` (except the files listed below) | [FLEX](https://github.com/purvaten/FLEX) (Tendulkar et al., CVPR 2023) | The FLEX repository has no license file. Files that FLEX took from GrabNet, VPoser and SMPL-X keep their Max Planck license headers. |
| `dataset/flex/models/grabnet_model.py`, `dataset/flex/pretrained_models/loader_grabnet.py` | [GrabNet](https://github.com/otaheri/GrabNet) | Max Planck non-commercial research license; see [licenses/GrabNet-LICENSE.txt](licenses/GrabNet-LICENSE.txt) |
| `dataset/human_body_prior/` | [human_body_prior / VPoser](https://github.com/nghorbani/human_body_prior) | Max Planck non-commercial research license; see [licenses/human_body_prior-LICENSE.txt](licenses/human_body_prior-LICENSE.txt) |
| `dataset/bps_torch/` | [bps_torch](https://github.com/otaheri/bps_torch) (Omid Taheri) | The repository has no license file; the source files carry Max Planck license headers. |
| `dataset/priormdm/` | [PriorMDM](https://github.com/priorMDM/priorMDM), which builds on [MDM](https://github.com/GuyTevet/motion-diffusion-model) | MIT; see [licenses/PriorMDM-MIT.txt](licenses/PriorMDM-MIT.txt). `utils/rotation_conversions.py` comes from PyTorch3D (BSD; see `dataset/priormdm/utils/PYTORCH3D_LICENSE`). The SMPL body-model files in `body_models/` and `transforms/` keep their Max Planck license headers. |
| `model/pointtransformer/` | [Point Transformer](https://github.com/POSTECH-CVLab/point-transformer), through HUMANISE | The repository has no license file. |
| `dataloader/`, `model/`, `trainer/`, `evaluate/`, `scripts/`, `utils/`, `dataset/data/`, `dataset/align_motion.py` | [HUMANISE](https://github.com/Silverster98/HUMANISE) (Wang et al., NeurIPS 2022) | MIT; see [licenses/HUMANISE-MIT.txt](licenses/HUMANISE-MIT.txt) |
| `saga/` | [SAGA](https://github.com/JiahaoPlus/SAGA) (Wu et al., ECCV 2022) | MIT; see [licenses/SAGA-MIT.txt](licenses/SAGA-MIT.txt) |

No data or model files from AMASS, BABEL, ScanNet, Scan2CAD, GRAB, SMPL-X, MANO, VPoser, GOAL or PriorMDM are
included. Download them from their websites under their own licenses, as described in [README.md](README.md).
