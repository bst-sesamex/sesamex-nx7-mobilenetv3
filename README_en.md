简体中文 | [English](./README.md)

# sesamex-nx7-mobilenetv3

MobileNetV3 image classification for BST **NX-7100-D032-L** — 6 BSTNNX FP16 packages, verified on board (C++ & Python demo).

- **Purpose**: Single-label image classification, top-5 probabilities over the 1000 ImageNet-1k classes.
- **Upstream**: timm (tf_ variants match the TensorFlow implementation, Apache-2.0)
- **Toolchain**: `bst_ai_tools:2.2.0-a2000l` (bst_run 2.2.0, compile-only `-sr -ss`)
- **Board runtime**: libbsnnrt v1.5.7 (BSNN 0.13 API), OpenCV 4.6, Ubuntu 24.04 aarch64

> MobileNetV3 adds SE blocks and h-swish; the 6 variants here (large/small x 0.75/1.0/minimal) are all 224x224, tf_ weights are TensorFlow ports.

## Models & parameters

| item | value |
|---|---|
| input | RGB, resize short side to round(size*256/224) + center crop; sizes per variant (224; `_rXXX` in the name = input edge), FP16, batch 1 |
| normalization | /255 then mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225) |
| output | `[1,1000]` logits; CPU softmax for probabilities (demo prints top-5) |

Classes: 1000 (ImageNet-1k).

## Supported models & on-board FPS

> Conditions: NX-7100-D032-L, pure inference, batch 1.

| model | FPS |
|---|---:|
| `tf_mobilenetv3_large_075.in1k` | **2601.25** |
| `tf_mobilenetv3_large_100.in1k` | **2485.03** |
| `tf_mobilenetv3_large_minimal_100.in1k` | **4200.80** |
| `tf_mobilenetv3_small_075.in1k` | **3166.96** |
| `tf_mobilenetv3_small_100.in1k` | **3124.41** |
| `tf_mobilenetv3_small_minimal_100.in1k` | **6177.42** |

Per-package SHA256 + validation: [manifest.yaml](./manifest.yaml) — recheck with `python3 tools/verify_models.py`.
Environment details: [runtime_envs.md](./runtime_envs.md).

## Layout

```
conversion/    timm weights→onnx export, batch compile script, upstream assets
model/a2000l/  6 compiled packages (5 files each)
runtime/cpp/   on-board C++ demo (CMake)
runtime/python/ on-board Python demo (ctypes → libbsnnrt, self-contained)
evaluator/     validation (MAE + cosine similarity, 100 random ImageNet images)
benchmarks/    on-board FPS results and how to reproduce them
test_data/     test images
tools/         verify / download / deploy / benchmark helpers
```

## Conversion

> Pipeline: timm safetensors to ONNX; runs on the x86 host.

```bash
pip3 install timm torch onnx

cd conversion
python3 export_onnx_mobilenetv3.py --weights-dir assets/pt --out-dir assets/onnx
# -> conversion/assets/onnx/<variant>.onnx (opset 17, NCHW)
```

> The export uses `timm.create_model(..., pretrained=False)` + `load_state_dict`
> on the safetensors, input name `input`, output name `output` (logits, no
> softmax in-graph).

The safetensors/.onnx files are committed under [conversion/assets/](./conversion/assets/) —
verify with `bash tools/download_assets.sh` or `python3 tools/verify_assets.py`
(SHA256 in [conversion/assets/MANIFEST.txt](./conversion/assets/MANIFEST.txt)).

## Compile

> Pipeline: ONNX to BSTNNX FP16; runs on the x86 host inside the docker toolchain.

```bash
cd conversion && bash compile.sh              # all 6 sizes -> conversion/output/a2000l/
python3 ../tools/verify_models.py             # after copying into ../model/a2000l
```

Compile flags: `bst_run -m=<onnx> -it=f16 -t=A2000L -sr -ss --no-color`.

## On-board test

> Environment: NX-7100-D032-L, Ubuntu 24.04 aarch64.

```bash
# C++
bash tools/deploy_to_board.sh <board-ip> <root-password> a2000l
cd runtime/cpp && bash build.sh
./build/mobilenetv3_demo -i ../../test_data/sample.jpg -m ../../model/a2000l/tf_mobilenetv3_large_075.in1k

# Python (ctypes, no pybsnn wheel needed)
cd runtime/python
python3 pybsnn_demo.py -i ../../test_data/sample.jpg -m ../../model/a2000l/tf_mobilenetv3_large_075.in1k --loop 100

# pure-inference FPS
/userdata/bsnn/app/bsnn-sampbench -m model/a2000l/tf_mobilenetv3_large_075.in1k/metadata.bin -l 100 -p 4
```

## Visual example

Input `test_data/sample.jpg`, model `tf_mobilenetv3_large_075.in1k`, measured on-board NX-7100-D032-L
output (top-1 goldfish 0.8589, C++/Python agree; the top-5 is overlaid in the
top-right corner of the output images):

| | file |
|---|---|
| C++ demo output (top-5 overlaid top-right) | [test_data/tf_mobilenetv3_large_075_cpp_a2000l.jpg](./test_data/tf_mobilenetv3_large_075_cpp_a2000l.jpg) |
| Python demo output (top-5 overlaid top-right) | [test_data/tf_mobilenetv3_large_075_py_a2000l.jpg](./test_data/tf_mobilenetv3_large_075_py_a2000l.jpg) |

The terminal also prints the top-5; reference output: [test_data/tf_mobilenetv3_large_075_py_a2000l.txt](./test_data/tf_mobilenetv3_large_075_py_a2000l.txt)

The top-5 is also printed to the terminal; reference output: [test_data/tf_mobilenetv3_large_075_py_a2000l.txt](./test_data/tf_mobilenetv3_large_075_py_a2000l.txt)

Reproduce (on the board):

```bash
# C++ (top-1 goldfish 0.8589, Inference 0.3 ms / 1949-FPS class)
./build/mobilenetv3_demo -i ../../test_data/sample.jpg -m ../../model/a2000l/tf_mobilenetv3_large_075.in1k -o out.jpg
# output should match test_data/tf_mobilenetv3_large_075_cpp_a2000l.jpg

# Python (same top-5 as C++)
cd ../python && python3 pybsnn_demo.py -i ../../test_data/sample.jpg -m ../../model/a2000l/tf_mobilenetv3_large_075.in1k --norm imagenet -o out.jpg
# output should match test_data/tf_mobilenetv3_large_075_py_a2000l.jpg
```

## Validation standard

100 images picked at random from the ImageNet validation sample (imagenetv2).
Validation metrics: **MAE** and **cosine similarity**.

- Board package (`pybsnn` backend) vs upstream ONNX (onnxruntime FP32 reference),
  compared tensor by tensor;
- Metric definitions:

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

- a tensor PASSES at cosine >= 0.99; the model result is its worst tensor;
- see [evaluator/README.md](./evaluator/README.md).

Measured results (100 random ImageNet images, per-tensor, single `[1,1000]` output):

| model | tensors passed | min cosine | max MAE | result |
|---|---|---|---|---|
| `tf_mobilenetv3_large_075.in1k` | 1/1 | 0.999070000 | 0.01436800 | PASS |
| `tf_mobilenetv3_large_100.in1k` | 1/1 | 0.999556000 | 0.01343700 | PASS |
| `tf_mobilenetv3_large_minimal_100.in1k` | 1/1 | 0.999682000 | 0.01194600 | PASS |
| `tf_mobilenetv3_small_075.in1k` | 1/1 | 0.999151000 | 0.01890600 | PASS |
| `tf_mobilenetv3_small_100.in1k` | 1/1 | 0.999774000 | 0.01574300 | PASS |
| `tf_mobilenetv3_small_minimal_100.in1k` | 1/1 | 0.999647000 | 0.01309000 | PASS |

## License

- Code / configs / docs: Apache-2.0, see [LICENSE](./LICENSE).
- Model weights (model/ packages and upstream safetensors/onnx): timm tf_mobilenetv3_large/small × 075/100/minimal_100
  weights are **Apache-2.0**; the compiled packages inherit it.
