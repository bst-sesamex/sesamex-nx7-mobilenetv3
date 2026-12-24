[English](./cls_en.md) | 简体中文

# Benchmark — MobileNetV3 图像分类

| 项目 | 值 |
|---|---|
| 任务 | 图像分类，6 个变体（见 FPS 表） |
| 芯片 | NX-7100-D032-L EVB S 32G |
| 精度 | FP16（BSTNNX `f16`） |
| 输入 | 224×224 RGB（各变体见根 README §2），batch 1 |
| 指标 | FPS，纯推理，含提交与等待，不含前后处理 |
| 工具 | `bsnn-sampbench`，板端硬件管线 |
| 迭代 | 100，4 并行 |
| runtime | libbsnnrt v1.5.7 |

## 实测 FPS

| 模型 | FPS |
|---|---:|
| `tf_mobilenetv3_large_075.in1k` | **2601.25** |
| `tf_mobilenetv3_large_100.in1k` | **2485.03** |
| `tf_mobilenetv3_large_minimal_100.in1k` | **4200.80** |
| `tf_mobilenetv3_small_075.in1k` | **3166.96** |
| `tf_mobilenetv3_small_100.in1k` | **3124.41** |
| `tf_mobilenetv3_small_minimal_100.in1k` | **6177.42** |

## 复现

```bash
# 主机侧推包
bash tools/deploy_to_board.sh <board-ip> <password> a2000l

# 板端单模型
/userdata/bsnn/app/bsnn-sampbench -m model/a2000l/<variant>/metadata.bin -l 100 -p 4

# 板端全部 6 个
bash tools/benchmark_all.sh a2000l 100
```

功能验证，输出 top-5：

```bash
cd runtime/cpp && bash build.sh
./build/mobilenet_demo -i ../../test_data/sample.jpg -m ../../model/a2000l/<variant>
```

环境说明见 [runtime_envs.md](../../runtime_envs.md)；各包 SHA256 见 [manifest.yaml](../../manifest.yaml)。
