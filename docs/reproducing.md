# Reproducing the paper

All commands run from the repository root, in the environment of `scripts/setup_env.sh` or the Docker image. `$DATA` is the data root described in the [README](../README.md#data). The paper used A100 80 GB GPUs.

Seeds are fixed at every stage:

* Training uses seed 42. The seed is set before the model is built, so the new layers start from the same weights in every run.
* The surface samples of each test mesh are seeded by the CRC32 of its key, so each evaluation of a checkpoint sees the same input.
* Point-cloud inputs are seeded per item with `--seed-pc`, and the Chamfer samples with `--seed-eval`.

## 1. Mesh tokenizer

Select the watertight training meshes and hold out 512 of them:

```bash
python scripts/prefilter_meshes.py \
    --data-glob "$DATA/cad-recode-v1.5/train/*/*.stl" \
    --out-train work_dirs/train_meshes.txt --out-heldout work_dirs/heldout_meshes.txt \
    --num-heldout 512 --seed 42 --num-workers 16
```

Pretrain the tokenizer by occupancy prediction. The defaults are the paper configuration: 256 latents of width 512, six self-attention blocks, 8,192 samples and 4,096 queries per mesh, batch size 8, AdamW at learning rate 2e-4 with cosine decay, 120k steps.

```bash
python scripts/pretrain_tokenizer.py --file-list work_dirs/train_meshes.txt \
    --log-path work_dirs/tokenizer --seed 42
```

The run writes `ckpt-<step>.pt` every 10k steps. Pass `--resume` to continue an interrupted run.

## 2. Caches

**Mesh latent caches** are necessary only for the cached mesh path (NeGECAD with mesh and images). They hold the frozen-encoder latents of each mesh in float16 shards:

```bash
TOK=work_dirs/tokenizer/ckpt-120000.pt
python scripts/build_latent_cache.py --mesh-encoder $TOK --train-root $DATA/cad-recode-v1.5 \
    --latent-cache-dir $DATA/latents/cad-recode-train
python scripts/build_latent_cache.py --mesh-encoder $TOK --split-dir $DATA/deepcad_test_mesh \
    --latent-cache-dir $DATA/latents/deepcad_test_mesh
python scripts/build_latent_cache.py --mesh-encoder $TOK --split-dir $DATA/fusion360_test_mesh_full \
    --latent-cache-dir $DATA/latents/fusion360_test_mesh_full

python scripts/finalize_latent_cache.py $DATA/latents/cad-recode-train --expected-keys 981865
python scripts/finalize_latent_cache.py $DATA/latents/deepcad_test_mesh --expected-keys 8046
python scripts/finalize_latent_cache.py $DATA/latents/fusion360_test_mesh_full --expected-keys 1725
```

The datasets refuse to start from a cache that does not hold every key of the split.

**Image cache.** The image modes render four views of each training mesh (128 px per view, supersampled from 500 px). Render them once before training:

```bash
python scripts/prerender_images.py --train-root $DATA/cad-recode-v1.5 --img-cache-dir $DATA/img_cache
python scripts/prerender_images.py --train-root $DATA/cad-recode-v1.5 --img-cache-dir $DATA/img_cache --finalize
```

Run several shards in parallel to make this faster (see the script's help). Test meshes are rendered during generation, so they need no cache.

## 3. Generator fine-tuning

All runs start from `Qwen/Qwen2-VL-2B-Instruct` and train for 120k steps with an effective batch size of 32, learning rate 2e-4 with cosine decay and 1,000 warm-up steps, and seed 42. The effective batch size is the per-GPU batch size x the accumulation steps x the GPU count. The default `--accum-steps 4` is for one GPU, so set `--accum-steps 2` for two GPUs.

**NeGECAD (mesh)** encodes the surface samples live with the frozen tokenizer. New samples are drawn in every epoch.

```bash
torchrun --nproc_per_node 2 scripts/train.py --mode mesh --data-path $DATA \
    --mesh-encoder work_dirs/tokenizer/ckpt-120000.pt \
    --batch-size 8 --accum-steps 2 --log-path work_dirs/negecad_mesh
```

**NeGECAD (mesh + images)** reads the cached latents and the prerendered views:

```bash
torchrun --nproc_per_node 2 scripts/train.py --mode img_mesh --data-path $DATA \
    --latent-cache-dir $DATA/latents/cad-recode-train --img-cache-dir $DATA/img_cache \
    --batch-size 8 --accum-steps 2 --log-path work_dirs/negecad_img_mesh
```

The other input modes are `pc` (point cloud), `img` (rendered views) and `pc_img` (the cadrille recipe, with a point cloud or views for each sample).

## 4. Evaluation

Generate one program per mesh with greedy decoding, then score it. For NeGECAD (mesh), the paper reports the mean of three draws of the surface samples, `--draw 0`, `--draw 43` and `--draw 44`:

```bash
CKPT=work_dirs/negecad_mesh/checkpoint-120000
for SPLIT in deepcad_test_mesh fusion360_test_mesh_full; do
  for DRAW in 0 43 44; do
    OUT=work_dirs/eval/negecad_mesh/$SPLIT/draw$DRAW
    python scripts/generate.py --mode mesh --data-path $DATA --split $SPLIT \
        --checkpoint-path $CKPT --mesh-encoder work_dirs/tokenizer/ckpt-120000.pt \
        --draw $DRAW --py-path $OUT/py
    python scripts/evaluate.py --gt-mesh-path $DATA/$SPLIT --pred-py-path $OUT/py --seed-eval 42
  done
done
```

NeGECAD (mesh + images) reads the latent cache of each test split, so one run gives its numbers:

```bash
python scripts/generate.py --mode img_mesh --data-path $DATA --split fusion360_test_mesh_full \
    --checkpoint-path work_dirs/negecad_img_mesh/checkpoint-120000 \
    --latent-cache-dir $DATA/latents/fusion360_test_mesh_full \
    --py-path work_dirs/eval/negecad_img_mesh/fusion360_test_mesh_full/py
python scripts/evaluate.py --gt-mesh-path $DATA/fusion360_test_mesh_full \
    --pred-py-path work_dirs/eval/negecad_img_mesh/fusion360_test_mesh_full/py --seed-eval 42
```

The cadrille baseline uses its released checkpoint with point-cloud input:

```bash
python scripts/generate.py --mode pc --data-path $DATA --split fusion360_test_mesh_full \
    --checkpoint-path maksimko123/cadrille --seed-pc 42 \
    --py-path work_dirs/eval/cadrille/fusion360_test_mesh_full/py
```

`evaluate.py` prints, for example:

```
mean iou: 0.897 median cd: 0.167
iou-eligible: ...
skip: 0 ir: 2.10 mean cd: ...
```

The first line gives the IoU and the CD (x 10<sup>3</sup>). The `skip: 0` line gives the IR in percent.

## 5. Expected numbers

IoU / CD / IR, as in Table 1 of the paper:

| Configuration | DeepCAD | Fusion360 |
|---|---|---|
| NeGECAD (mesh), mean of draws 0, 43 and 44 | 89.7 / .17 / 2.1 | 82.7 / .17 / 4.8 |
| NeGECAD (mesh + images) | 89.3 / .17 / 3.0 | 83.0 / .17 / 5.3 |

## 6. Tokenizer ablations

The rows of Table 4 retrain the tokenizer with one setting changed and then fine-tune the generator again. `scripts/pretrain_tokenizer.py` sets the number of self-attention blocks with `--depth` and removes the attributes with `--in-feat 0` (positions only). The generator scripts read these settings from the tokenizer checkpoint.

## 7. Surface IoU and curved / prismatic split

See [analysis.md](analysis.md).
