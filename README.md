# NeGECAD: Neural Geometry Encoding for CAD Program Reconstruction of Curved Surfaces

**AAAI 2027** | [Project page](https://negecad.github.io)

Leonardo, Zhenyang Liu, Xiaodong Ge, Qi Deng, Bin Li, Xiangyang Xue

College of Computer Science and Artificial Intelligence, Fudan University

![NeGECAD overview](docs/assets/overview.png)

CAD program reconstruction recovers an executable modeling program from observed 3D geometry. Pipelines built on large language models usually reduce the input to a sparse point cloud, which keeps the global shape but loses the dense local surface structure that precise construction parameters depend on. NeGECAD replaces the point cloud with **mesh latent tokens**: a mesh tokenizer compresses 8,192 attributed surface samples into 256 tokens, and a Qwen2-VL-2B generator reads them and writes a CadQuery program. The tokenizer is pretrained as the encoder of an occupancy autoencoder, from 3D geometry alone, without any CAD programs.

This repository contains the full pipeline of the paper: tokenizer pretraining, generator fine-tuning on CAD-Recode, program generation, scoring (IoU, Chamfer distance, invalidity ratio, surface IoU) and the curved / prismatic split of the test sets.

## Results

Single-run greedy decoding on the DeepCAD and Fusion360 test sets. CD is the median Chamfer distance x 10<sup>3</sup>, and IR is the share of meshes without an executable program.

| Method | Input | DeepCAD IoU&uarr; | CD&darr; | IR&darr; | Fusion360 IoU&uarr; | CD&darr; | IR&darr; |
|---|---|---|---|---|---|---|---|
| CAD-Recode | point cloud | 87.1 | .18 | 3.1 | 79.1 | .19 | 5.0 |
| cadrille | point cloud | 87.1 | .18 | 2.1 | 79.8 | .19 | 2.8 |
| CADReasoner (t=1) | point cloud + 8 views | 88.3 | .17 | 1.5 | 82.4 | .17 | 4.0 |
| **NeGECAD** | mesh | **89.7** | **.17** | 2.1 | 82.7 | **.17** | 4.8 |
| **NeGECAD** | mesh + 4 views | 89.3 | **.17** | 3.0 | **83.0** | **.17** | 5.3 |

Baseline numbers are taken from the respective papers. With the same 256-token input budget, NeGECAD improves on cadrille by 2.6 IoU on DeepCAD and 2.9 on Fusion360, and the gain is largest on meshes with curved features. See the paper for the surface IoU, the curved / prismatic analysis, the CADBench noisy-mesh evaluation and the ablations.

## Method

<p align="center"><img src="docs/assets/tokenizer.png" width="420" alt="Mesh tokenizer"></p>

* **Mesh tokenizer** (`negecad/tokenizer`). 8,192 surface samples, each with its position and five attribute channels (the face normal, the dihedral sharpness and the distance to the nearest sharp edge), are embedded and cross-attended by 256 learned queries, then refined by six self-attention blocks. An occupancy decoder classifies query points as inside or outside the solid, which trains the encoder without supervision. After pretraining, the encoder is frozen.
* **Generator** (`negecad/model`). A linear projection and a tanh gate initialized at zero write the 256 mesh tokens into the input sequence of Qwen2-VL-2B-Instruct. The whole model is fine-tuned on CAD-Recode v1.5 to emit CadQuery programs. Rendered views, when used, go through the Qwen2-VL vision tower.

## Installation

The code was developed and tested on Linux with Python 3.10, CUDA 12.1 and A100 GPUs. All versions are pinned in `requirements.txt`.

```bash
git clone https://github.com/Hyrsta/NeGECAD.git
cd NeGECAD
bash scripts/setup_env.sh          # creates ./.venv
source .venv/bin/activate
```

or with Docker:

```bash
docker build -t negecad .
docker run --gpus all -it -v /path/to/data:/data negecad
```

Notes:

* Use one of the two commands above rather than `pip install -r requirements.txt`. The pinned CadQuery commit declares dependency bounds that disagree with the tested versions, so the setup installs the pinned versions with `--no-deps` and then installs this package with `pip install --no-deps -e .`.
* The pinned `cadquery-ocp` wheel needs glibc 2.35 (Ubuntu 22.04 or newer). On older systems, use Docker.
* PyTorch3D installs from a prebuilt wheel. If that wheel cannot be downloaded, build it with `scripts/build_pytorch3d.sh`.
* The OpenCascade kernel loads `libGL.so.1`. `setup_env.sh` installs it with apt as root, or unpacks a user-space copy into the virtual environment.

## Data

This repository does not distribute datasets or model weights. Download each dataset from its source and follow its terms of use.

* **CAD-Recode v1.5** (training, 981,865 programs): [huggingface.co/datasets/filapro/cad-recode-v1.5](https://huggingface.co/datasets/filapro/cad-recode-v1.5)
* **DeepCAD** test set (8,046 meshes) and **Fusion360** reconstruction test set (1,725 meshes): the mesh versions used by CAD-Recode and cadrille.

The scripts expect one data root:

```
$DATA/
├── cad-recode-v1.5/
│   ├── train.pkl              # [{"mesh_path": ..., "py_path": ...}, ...]
│   ├── val.pkl
│   └── train/batch_*/*.stl, *.py
├── deepcad_test_mesh/*.stl
└── fusion360_test_mesh_full/*.stl
```

## Usage

The complete set of commands, with the expected numbers, is in [docs/reproducing.md](docs/reproducing.md). In short:

```bash
# 1. Pretrain the mesh tokenizer (occupancy, 120k steps).
python scripts/prefilter_meshes.py --data-glob "$DATA/cad-recode-v1.5/train/*/*.stl" \
    --out-train work_dirs/train_meshes.txt --out-heldout work_dirs/heldout_meshes.txt
python scripts/pretrain_tokenizer.py --file-list work_dirs/train_meshes.txt --log-path work_dirs/tokenizer

# 2. Fine-tune the generator with mesh input (120k steps, effective batch 32).
torchrun --nproc_per_node 2 scripts/train.py --mode mesh --data-path $DATA \
    --mesh-encoder work_dirs/tokenizer/ckpt-120000.pt --accum-steps 2 --log-path work_dirs/negecad_mesh

# 3. Generate programs for a test set and score them.
python scripts/generate.py --mode mesh --data-path $DATA --split fusion360_test_mesh_full \
    --checkpoint-path work_dirs/negecad_mesh/checkpoint-120000 \
    --mesh-encoder work_dirs/tokenizer/ckpt-120000.pt --py-path work_dirs/eval/fusion360/py
python scripts/evaluate.py --gt-mesh-path $DATA/fusion360_test_mesh_full \
    --pred-py-path work_dirs/eval/fusion360/py --seed-eval 42
```

`evaluate.py` prints the mean IoU, the median CD and the invalidity ratio (the `skip: 0` line), and writes the executed meshes and per-mesh scores next to the programs. The surface IoU and the curved / prismatic split are described in [docs/analysis.md](docs/analysis.md).

Every training run writes `run_manifest.json` to its output directory. It records the configuration, the hashes of the data index and the tokenizer checkpoint, the git commit and the hashes of the source files.

### From Python

To reconstruct one mesh without the dataset layout:

```python
import torch
import trimesh

from negecad.data import MeshInput
from negecad.data.cad_recode import PROMPT
from negecad.model import NeGECADModel, collate, load_processor
from negecad.tokenizer import sample_surface_with_features

mesh_input = MeshInput.from_encoder("work_dirs/tokenizer/ckpt-120000.pt")
model = NeGECADModel.from_pretrained(
    "work_dirs/negecad_mesh/checkpoint-120000",
    mesh_input=mesh_input,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
processor = load_processor()

points, features = sample_surface_with_features(trimesh.load("part.stl", force="mesh"))
row = {"description": PROMPT, "file_name": "part", "mesh_points": points, "mesh_feats": features}
batch = collate([row], processor, n_points=256, mesh_input=mesh_input, inference=True)
inputs = {key: value.to(model.device) for key, value in batch.items() if torch.is_tensor(value)}
output = model.generate(**inputs, max_new_tokens=768)
program = processor.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
print(program)  # a CadQuery program that leaves its solid in the variable `r`
```

`MeshInput` states where the mesh tokens come from (the frozen tokenizer, or a latent cache) and their shape. The dataset, the batch collation and the model take the same object.

## Repository layout

| Path | Contents |
|---|---|
| `negecad/tokenizer/` | mesh tokenizer: surface sampling and attributes, encoder, occupancy decoder, pretraining data, latent cache |
| `negecad/model/` | the generator (Qwen2-VL with point and mesh inputs), batch collation, checkpoint checks |
| `negecad/data/` | CAD-Recode and test-set datasets, the mesh input of a run, point sampling, multi-view rendering, image cache |
| `negecad/evaluation/` | program execution, IoU / CD / IR, surface IoU, curved / prismatic classification |
| `negecad/utils/` | seeding, run provenance, logging and file helpers |
| `scripts/` | command-line entry points and environment setup |
| `tests/` | unit and integration tests (`pytest`) |
| `docs/` | reproduction guide and analysis protocol |

## Tests

```bash
pip install pytest ruff
pytest
ruff check . && ruff format --check .
```

The tests run on the CPU in about a minute and need no trained weights. They build a small, randomly initialized Qwen2-VL, so the forward pass, the loss and generation are tested on the real model code. The collation tests download the Qwen2-VL processor, and the point-cloud test needs PyTorch3D. Each of these is skipped when its requirement is not available.

## License

The code is released under the [Apache License 2.0](LICENSE). It builds on [cadrille](https://github.com/col14m/cadrille) (Apache 2.0) and on the Qwen2-VL implementation of [Hugging Face Transformers](https://github.com/huggingface/transformers) (Apache 2.0). The tokenizer architecture follows [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet). The files derived from other projects and the changes made to them are listed in [NOTICE](NOTICE). The copyright line in `LICENSE` is the one of the upstream cadrille project.

Datasets and model weights are not covered by this license. CAD-Recode, DeepCAD, Fusion360 and Qwen2-VL-2B-Instruct each have their own terms, and some of them do not permit commercial use.

## Acknowledgements

We thank the authors of [cadrille](https://github.com/col14m/cadrille), [CAD-Recode](https://github.com/filaPro/cad-recode), [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) and [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL) for releasing their code and models.

## Citation

```bibtex
@inproceedings{leonardo2027negecad,
  title     = {{NeGECAD}: Neural Geometry Encoding for {CAD} Program Reconstruction of Curved Surfaces},
  author    = {Leonardo and Liu, Zhenyang and Ge, Xiaodong and Deng, Qi and Li, Bin and Xue, Xiangyang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
