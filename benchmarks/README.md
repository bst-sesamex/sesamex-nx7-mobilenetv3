简体中文 | [English](./README_en.md)

# benchmarks — 板端 FPS 实测

> MobileNetV3 图像分类在 NX-7100-D032-L 上的板端 FPS 实测。

## 实测 FPS

| 模型 | FPS |
|---|---:|
| `tf_mobilenetv3_large_075.in1k` | **2601.25** |
| `tf_mobilenetv3_large_100.in1k` | **2485.03** |
| `tf_mobilenetv3_large_minimal_100.in1k` | **4200.80** |
| `tf_mobilenetv3_small_075.in1k` | **3166.96** |
| `tf_mobilenetv3_small_100.in1k` | **3124.41** |
| `tf_mobilenetv3_small_minimal_100.in1k` | **6177.42** |

详细测试条件与逐模型复现命令见 [a2000l/cls.md](./a2000l/cls.md)。

## 复现

```bash
# 主机侧推包
bash tools/deploy_to_board.sh <board-ip> <password> a2000l

# 板端全部 6 个规格
bash tools/benchmark_all.sh a2000l 100
```

> batch 1，板端硬件管线纯推理。环境见 [runtime_envs.md](../runtime_envs.md)。
