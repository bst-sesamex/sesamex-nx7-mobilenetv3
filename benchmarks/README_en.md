简体中文 | [English](./README.md)

# benchmarks — On-board FPS

> MobileNetV3 image classification FPS measured on NX-7100-D032-M.

## Measured FPS

| model | FPS |
|---|---:|
| `tf_mobilenetv3_large_075.in1k` | **2601.25** |
| `tf_mobilenetv3_large_100.in1k` | **2485.03** |
| `tf_mobilenetv3_large_minimal_100.in1k` | **4200.80** |
| `tf_mobilenetv3_small_075.in1k` | **3166.96** |
| `tf_mobilenetv3_small_100.in1k` | **3124.41** |
| `tf_mobilenetv3_small_minimal_100.in1k` | **6177.42** |

Conditions and per-model commands: [a2000l/cls.md](./a2000l/cls.md).

## Reproduce

```bash
# host side: push packages
bash tools/deploy_to_board.sh <board-ip> <password> a2000l

# board side: all 6 sizes
bash tools/benchmark_all.sh a2000l 100
```

> batch 1, board hardware pipeline, pure inference. Environment: [runtime_envs.md](../runtime_envs.md).
