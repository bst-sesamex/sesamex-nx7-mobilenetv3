简体中文 | [English](./README.md)

# evaluator — Accuracy validation

> Per-tensor comparison between the board package and the upstream ONNX, metrics: MAE and cosine similarity.

## Validation standard

100 images picked at random from the ImageNet validation sample (imagenetv2);
board package vs upstream ONNX FP32 reference, per tensor (single `[1,1000]` output).

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

> a tensor PASSES at cosine >= 0.99; the model result is its worst tensor;
> zero-norm tensors are skipped.

## Measured results

| model | tensors passed | min cosine | max MAE | result |
|---|---|---|---|---|
| `tf_mobilenetv3_large_075.in1k` | 1/1 | 0.999070000 | 0.01436800 | PASS |
| `tf_mobilenetv3_large_100.in1k` | 1/1 | 0.999556000 | 0.01343700 | PASS |
| `tf_mobilenetv3_large_minimal_100.in1k` | 1/1 | 0.999682000 | 0.01194600 | PASS |
| `tf_mobilenetv3_small_075.in1k` | 1/1 | 0.999151000 | 0.01890600 | PASS |
| `tf_mobilenetv3_small_100.in1k` | 1/1 | 0.999774000 | 0.01574300 | PASS |
| `tf_mobilenetv3_small_minimal_100.in1k` | 1/1 | 0.999647000 | 0.01309000 | PASS |

> Conditions: NX-7100-D032-M, 100 random ImageNet images (seed 0).

## Usage

Two scripts with split roles: `eval_collect_board.py` runs the compiled package
**on the board** and saves raw outputs; `eval_validate.py` runs the ONNX
reference **on the PC** and scores.

```bash
# 1. board: run the package on 100 ImageNet images, save raw outputs
python3 eval_collect_board.py \
    --model ../model/a2000l/tf_mobilenetv3_large_075.in1k --task cls \
    --images /data/imagenet/val --limit 100 --seed 0 \
    --save-out raw_tf_mobilenetv3_large_075.in1k.npz

# 2. PC: same images through the upstream ONNX FP32 reference
python3 eval_validate.py --backend onnx \
    --model ../conversion/assets/onnx/tf_mobilenetv3_large_075.in1k.onnx --task cls \
    --images /path/to/imagenet/val --limit 100 --seed 0 \
    --save-out raw_onnx.npz

# 3. score (on the PC)
python3 eval_validate.py --compare raw_onnx.npz raw_tf_mobilenetv3_large_075.in1k.npz
```

> Image selection is defined by the directory and `--seed` (default 0); both
> backends must use the same `--images` and `--seed`.
> cls preprocessing: resize short side round(size*256/224) + center crop + /255 +
> mean/std (mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)); identical on both sides.

## Consistency notes

- PC reference (onnxruntime) and board use the **identical** preprocessing and
  image order;
- the comparison is on **raw model outputs** (logits, no softmax), so the metrics
  reflect compile accuracy only.
