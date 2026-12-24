简体中文 | [English](./README.md)

# conversion — Model compilation

> Pipeline: timm safetensors to ONNX, then BSTNNX FP16 compile via the docker toolchain, target chip **NX-7100-D032-L**.

```
.safetensors --export_onnx_mobilenetv3.py--> .onnx --compile.sh (docker bst_run)--> model/a2000l/<variant>/
```

| file | description |
|---|---|
| `export_onnx_mobilenetv3.py` | timm weights export, opset 17, NCHW, logits output |
| `assets/pt/`, `assets/onnx/` | upstream safetensors and exported ONNX, committed in-repo |
| `assets/MANIFEST.txt` | size + SHA256 list of all assets, checked by `tools/verify_assets.py` |
| `compile.sh [variant] [onnx_dir]` | batch compile, docker image `bst_ai_tools:2.2.0-a2000l` |

## Usage

```bash
# 1. verify in-repo assets
bash ../tools/download_assets.sh

# 2. compile
bash compile.sh                      # all 6 sizes
bash compile.sh tf_mobilenetv3_large_075.in1k              # single size

# 3. verify outputs (copy into model/a2000l/ first)
python3 ../tools/verify_models.py --repo ..
```

Compile flags:

```bash
bst_run -m=<variant>.onnx -it=f16 -t=A2000L -sr -ss --no-color
```

- `-it=f16`: FP16 compile, no quantization or calibration
- `-sr -ss`: compile only, no Golden, no simulation
- each model produces 5 files: metadata, weight_0, weight_1, low_level_dag_0, rvv_lib

## Preprocessing

Classification preprocessing (training-matched): resize short side to
round(size*256/224) → center crop size×size → /255 → mean/std normalization
(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)). mean/std run on the **runtime side** (the package input is
the /255 image as float16, un-normalized); implementations in
[../runtime/python/pybsnn_demo.py](../runtime/python/pybsnn_demo.py) and
[../runtime/cpp/src/image_process.cpp](../runtime/cpp/src/image_process.cpp).

## Notes

- per-variant input sizes: root README §2 (`_rXXX` in the name = input edge)
- whole-graph conversion and compile, no model splitting
