简体中文 | [English](./cls.md)

# Benchmark — MobileNetV3 image classification

| item | value |
|---|---|
| task | image classification, 6 variants (see FPS table) |
| chip | NX-7100-D032-M EVB S 32G |
| precision | FP16 (BSTNNX `f16`) |
| input | RGB, per-variant sizes (root README §2), batch 1 |
| metric | FPS, pure inference, submit+wait included, pre/post-processing excluded |
| tool | `bsnn-sampbench`, board hardware pipeline |
| iterations | 100, 4 parallel |
| runtime | libbsnnrt v1.5.7 |

## Measured FPS

| model | FPS |
|---|---:|
| `tf_mobilenetv3_large_075.in1k` | **2601.25** |
| `tf_mobilenetv3_large_100.in1k` | **2485.03** |
| `tf_mobilenetv3_large_minimal_100.in1k` | **4200.80** |
| `tf_mobilenetv3_small_075.in1k` | **3166.96** |
| `tf_mobilenetv3_small_100.in1k` | **3124.41** |
| `tf_mobilenetv3_small_minimal_100.in1k` | **6177.42** |

## Reproduce

```bash
# host side: push packages
bash tools/deploy_to_board.sh <board-ip> <password> a2000l

# board side: single model
/userdata/bsnn/app/bsnn-sampbench -m model/a2000l/<variant>/metadata.bin -l 100 -p 4

# board side: all 6
bash tools/benchmark_all.sh a2000l 100
```

Functional check printing top-5:

```bash
cd runtime/cpp && bash build.sh
./build/mobilenet_demo -i ../../test_data/sample.jpg -m ../../model/a2000l/<variant>
```

Environment: [runtime_envs.md](../../runtime_envs.md); per-package SHA256: [manifest.yaml](../../manifest.yaml).
