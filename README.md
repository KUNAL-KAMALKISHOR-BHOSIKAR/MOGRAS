# MOGRAS: Human Motion with Grasping in 3D Scenes

**BMVC 2025 Workshop on From Scene Understanding to Human Modeling (SU2HM) · Oral**

Kunal Bhosikar<sup>1</sup>, Siddharth Katageri<sup>1</sup>, Vivek Madhavaram<sup>1</sup>, Kai Han<sup>2</sup>, Charu Sharma<sup>1</sup><br>
<sup>1</sup>Machine Learning Lab, IIIT Hyderabad · <sup>2</sup>Visual AI Lab, The University of Hong Kong

[Project page](https://kunal-kamalkishor-bhosikar.github.io/projects/MOGRAS/) · [arXiv](https://arxiv.org/abs/2510.22199) · [Paper (PDF)](https://arxiv.org/pdf/2510.22199) · [Dataset](https://huggingface.co/datasets/kunalbhosikar/MOGRAS)

![MOGRAS: a person walks through a 3D scene to a small object and grasps it](assets/teaser.jpg)

MOGRAS is a large synthetic dataset of full-body human motion in which a person walks through a 3D indoor
scene and grasps a small object: 14.2k sequences, 0.8M frames, 507 ScanNet scenes and 47 GRAB objects.
GNet++ adds a scene encoder to GOAL's grasp generator (GNet), so that the generated grasps take the
surrounding scene into account and avoid colliding with it.

This repository contains:

- **The dataset generation pipeline.** It aligns walking motions from AMASS to ScanNet scenes, places a GRAB
  object on a nearby receptacle, synthesizes a full-body grasp with a scene-aware version of FLEX, and fills
  in the motion between the walk and the grasp with PriorMDM.
- **GNet++.** Training, inference and evaluation code, built on [GOAL](https://github.com/otaheri/GOAL).

## Repository layout

| Path | Contents |
| --- | --- |
| `dataset/align_motion.py` | Main generation script: walk alignment, object placement, grasp synthesis and motion infilling |
| `dataset/scenes_refine.py` | Scene refinement: aligns ScanNet floors to the z = 0 plane |
| `dataset/export_sequence.py` | Rebuilds the scene, object and body meshes of a sequence from the released dataset |
| `dataset/grabpose_forscene.py`, `dataset/flex/` | Scene-aware full-body grasp synthesis, built on [FLEX](https://github.com/purvaten/FLEX) |
| `dataset/priormdm/` | Motion infilling with [PriorMDM](https://github.com/priorMDM/priorMDM) |
| `dataset/preproc.py`, `dataset/augment_pos_ori.py` | Turn the generated sequences into GNet++ training data |
| `dataset/align_sub.py`, `dataset/preproc_saga.py` | Extra data preparation (sub-sampled alignments, and inputs for the SAGA baseline) |
| `goal/` | GNet++ (`GNet_train.py`, `GNet_inference*.py`, `evaluate.py`), based on GOAL. Also has our PONet and GrabNet experiment scripts. |
| `saga/` | Our changes to [SAGA](https://github.com/JiahaoPlus/SAGA), used as a baseline. Copy these files over a clone of SAGA. |
| `model/`, `trainer/`, `dataloader/`, `evaluate/`, `scripts/`, `utils/` | Scene and trajectory models and shared utilities, based on [HUMANISE](https://github.com/Silverster98/HUMANISE) |

## Installation

We used Linux with Python 3.9, PyTorch 1.10.0 and CUDA 10.2.

```bash
git clone https://github.com/KUNAL-KAMALKISHOR-BHOSIKAR/MOGRAS.git
cd MOGRAS
conda create -n mogras python=3.9 -y
conda activate mogras

# PyTorch, PyTorch3D and Kaolin
conda install pytorch==1.10.0 torchvision==0.11.0 cudatoolkit=10.2 -c pytorch -y
conda install -c fvcore -c iopath -c conda-forge fvcore iopath -y
conda install -c pytorch3d pytorch3d=0.7.4 -y
pip install kaolin==0.12.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-1.10.0_cu102.html

# Everything else (psbody-mesh needs the Boost headers: sudo apt install libboost-dev)
pip install -r requirements.txt
pip install ./dataset/bps_torch

# CUDA operators of the Point Transformer scene encoder
cd model/pointtransformer && python setup.py install && cd ../..
```

## The MOGRAS dataset

The dataset is on [Hugging Face](https://huggingface.co/datasets/kunalbhosikar/MOGRAS). It is gated, so accept the terms on
that page first. This release holds the training split (11,479 sequences) as SMPL-X motion and object poses, with
no ScanNet, GRAB or SMPL-X files; the dataset page describes the format. To download it into this repository
(`hf` comes with a recent `huggingface_hub`: `pip install -U huggingface_hub`, then `hf auth login`):

```bash
hf download kunalbhosikar/MOGRAS --repo-type dataset --local-dir downloads/mogras
mkdir -p data/motion
unzip -q downloads/mogras/MOGRAS_train.zip -d data/motion/
cp downloads/mogras/scene_refinement.npz data/motion/align_walk_grasp_scene/
```

`dataset/export_sequence.py` rebuilds a sequence's scene, object and body meshes from your own copies of ScanNet,
GRAB and SMPL-X, set up as described in the next section:

```bash
python dataset/export_sequence.py \
    --sequence data/motion/align_walk_grasp_scene/walk/train/scene0000_000180_f678327a-3b67-4a28-83d7-630aab5f942a \
    --index 0 --out exports/example
```

## Data and models

The datasets and body models that MOGRAS is built from have licenses that do not allow us to redistribute
them. Register on each website, download the files, and arrange them under `data/` in this repository. The
paths in `utils/configuration.py` and `dataset/flex/tools/config.py` point there.

```
data/
├── models_smplx_v1_1/
│   ├── smplx/                      SMPL-X v1.1 (SMPLX_NEUTRAL.npz, ...)         https://smpl-x.is.tue.mpg.de
│   └── mano/                       MANO (MANO_LEFT.pkl, MANO_RIGHT.pkl)          https://mano.is.tue.mpg.de
├── scannetv2/
│   ├── scans/                      ScanNet v2 scans (*_vh_clean_2.labels.ply)   http://www.scan-net.org
│   └── scannet_refined_scenes/     written by dataset/scenes_refine.py
├── scan2cad/full_annotations.json  Scan2CAD annotations                         https://github.com/skanti/Scan2CAD
├── obj/
│   ├── contact_meshes/*.ply        GRAB object meshes                           https://grab.is.tue.mpg.de
│   ├── bps.npz                     GRAB BPS points                              https://grab.is.tue.mpg.de
│   └── obj_info.npy                from FLEX                                    https://github.com/purvaten/FLEX
├── sbj/                            body files from FLEX (sbj.zip)               https://github.com/purvaten/FLEX
├── motion/
│   ├── pure_motion_my/walk/        AMASS walking segments, extracted with BABEL labels
│   │                               using HUMANISE's dataset/babel_process.py    https://github.com/Silverster98/HUMANISE
│   └── align_walk_grasp_scene/     MOGRAS sequences: download them (see above) or generate them
└── mdm/
    ├── model_save/root_horizontal_finetuned/model000280000.pt
    │                               PriorMDM "root_horizontal_control" model     https://github.com/priorMDM/priorMDM
    └── body_models/smpl/           SMPL files used by MDM                       https://github.com/GuyTevet/motion-diffusion-model
```

Pretrained models go inside the code folders:

- **FLEX checkpoints** go in `dataset/flex/pretrained_models/ckpts/`: VPoser v2.0 (as `vposer_amass/`),
  GrabNet's `coarsenet.pt` and `refinenet.pt`, and `pgp.pth`. The FLEX README has the download links.
- **GOAL's GNet model** (`GNet_model.pt`, from the [GOAL website](https://goal.is.tue.mpg.de)) goes in
  `goal/models/GNet_model.pt`. GNet++ is fine-tuned from it.

The GNet++ data scripts also load two files that no script in this repository creates: `data/obj/bps.pt`, the
BPS basis used for the objects, and pre-processed scene point clouds in
`data/scannetv2/refined_preprocessing/scannet_scenes/<scene>.npy`.

## Generating the dataset

Run these commands from the repository root.

```bash
# 1. Scene refinement: align the ScanNet floors to z = 0
python dataset/scenes_refine.py

# 2. Walk alignment, object placement, grasp synthesis and motion infilling.
#    Writes data/motion/align_walk_grasp_scene/walk/<split>/<scene>_<motion>/anno.pkl
for split in train val test; do
  python dataset/align_motion.py --anno_path data/motion/align_walk_grasp_scene \
      --action walk --split $split --use_ground_refined_scene --sort_scene --save
done
```

Add `--visualize --rendering` to `align_motion.py` to also render a video of each generated sequence.

## GNet++

**Training data.** Run these from the repository root for each split (`train`, `val` and `test`):

```bash
python dataset/preproc.py --action walk --only_grasp True --phase train
# preproc.py writes results/GNet_data_wscene_wreceptacle_train.npy; move it next to the sequences
mv results/GNet_data_wscene_wreceptacle_train.npy data/motion/align_walk_grasp_scene/
python dataset/augment_pos_ori.py --split train --output_path data/motion/align_walk_grasp_scene
```

**Training, inference and evaluation.** Run these from inside `goal/`:

```bash
cd goal

# Fine-tune GOAL's GNet into GNet++. The paper's hyper-parameters are set in GNet_train.py.
# Checkpoints are saved in <work-dir>/<experiment>/snapshots/
python GNet_train.py --work-dir ../outputs/gnetpp --grab-path ../data/motion/align_walk_grasp_scene \
    --smplx-path ../data/models_smplx_v1_1 --gnet-model-path models/GNet_model.pt

# Generate grasps (5 samples each). Results are written to <work-dir>/goal_epoch1
python GNet_inference_batched.py --work-dir ../outputs/gnetpp_results \
    --gnet-model-path ../outputs/gnetpp/<experiment>/snapshots/<checkpoint>.pt

# Scene and object penetration: set root_dir at the bottom of evaluate.py to the results folder, then run
python evaluate.py
```

## Citation

```bibtex
@inproceedings{bhosikar2025mogras,
  title         = {{MOGRAS}: Human Motion with Grasping in {3D} Scenes},
  author        = {Bhosikar, Kunal and Katageri, Siddharth and Madhavaram, Vivek and Han, Kai and Sharma, Charu},
  booktitle     = {British Machine Vision Conference (BMVC) Workshop on From Scene Understanding to Human Modeling (SU2HM)},
  year          = {2025},
  eprint        = {2510.22199},
  archivePrefix = {arXiv},
  url           = {https://kunal-kamalkishor-bhosikar.github.io/projects/MOGRAS/}
}
```

## Acknowledgements

This code builds on [GOAL](https://github.com/otaheri/GOAL), [GrabNet](https://github.com/otaheri/GrabNet),
[FLEX](https://github.com/purvaten/FLEX), [HUMANISE](https://github.com/Silverster98/HUMANISE),
[PriorMDM](https://github.com/priorMDM/priorMDM), [MDM](https://github.com/GuyTevet/motion-diffusion-model),
[SAGA](https://github.com/JiahaoPlus/SAGA), [VPoser](https://github.com/nghorbani/human_body_prior),
[bps_torch](https://github.com/otaheri/bps_torch) and
[Point Transformer](https://github.com/POSTECH-CVLab/point-transformer). We thank their authors for releasing
their code. MOGRAS also relies on [AMASS](https://amass.is.tue.mpg.de), [BABEL](https://babel.is.tue.mpg.de),
[ScanNet](http://www.scan-net.org), [Scan2CAD](https://github.com/skanti/Scan2CAD),
[GRAB](https://grab.is.tue.mpg.de), [SMPL-X](https://smpl-x.is.tue.mpg.de) and [MANO](https://mano.is.tue.mpg.de).

## License

GNet++ is a modified version of GOAL, so this code is released for **non-commercial scientific research only**,
under the same terms as GOAL; see [LICENSE](LICENSE). Code taken from other projects keeps its original license;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The datasets and models listed above are covered by their
own licenses.
