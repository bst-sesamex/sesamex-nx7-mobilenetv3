[English](./README_en.md) | 简体中文

# evaluator — 精度验证

> 对板端编译包与上游 ONNX 做逐张量对比，指标为 MAE 与余弦相似度。

## 验证标准

从 ImageNet 验证集样本（imagenetv2）随机挑选 100 张图片，板端编译包与上游 ONNX FP32 参考逐张量对比（输出 `[1,1000]` 单张量）。

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

> 逐张量余弦相似度 ≥ 0.99 判 PASS，模型结果取最差张量；零范数张量无定义，不计 PASS。

## 实测结果

| 模型 | 通过张量 | 最低余弦相似度 | 最大 MAE | 结果 |
|---|---|---|---|---|
| `tf_mobilenetv3_large_075.in1k` | 1/1 | 0.999070000 | 0.01436800 | PASS |
| `tf_mobilenetv3_large_100.in1k` | 1/1 | 0.999556000 | 0.01343700 | PASS |
| `tf_mobilenetv3_large_minimal_100.in1k` | 1/1 | 0.999682000 | 0.01194600 | PASS |
| `tf_mobilenetv3_small_075.in1k` | 1/1 | 0.999151000 | 0.01890600 | PASS |
| `tf_mobilenetv3_small_100.in1k` | 1/1 | 0.999774000 | 0.01574300 | PASS |
| `tf_mobilenetv3_small_minimal_100.in1k` | 1/1 | 0.999647000 | 0.01309000 | PASS |

> 测试条件：NX-7100-D032-L，ImageNet 随机 100 张（seed 0）。

## 使用方法

两个脚本分工：`eval_collect_board.py` 在**板端**跑编译包存原始输出；`eval_validate.py` 在 **PC** 跑 ONNX 参考并打分。

```bash
# 1. 板端：对 100 张 ImageNet 图跑编译包并保存原始输出
python3 eval_collect_board.py \
    --model ../model/a2000l/tf_mobilenetv3_large_075.in1k --task cls \
    --images /data/imagenet/val --limit 100 --seed 0 \
    --save-out raw_tf_mobilenetv3_large_075.in1k.npz

# 2. PC：同批图片走上游 ONNX FP32 参考
python3 eval_validate.py --backend onnx \
    --model ../conversion/assets/onnx/tf_mobilenetv3_large_075.in1k.onnx --task cls \
    --images /path/to/imagenet/val --limit 100 --seed 0 \
    --save-out raw_onnx.npz

# 3. 打分（PC 上）
python3 eval_validate.py --compare raw_onnx.npz raw_tf_mobilenetv3_large_075.in1k.npz
```

> 图片选取由目录与 `--seed` 决定，默认 0；两个后端用相同 `--images` 和 `--seed` 保证图片集一致。
> cls 预处理：resize 短边 round(size·256/224) + 中心裁剪 + /255 + mean/std（mean=(0.485, 0.456, 0.406)，std=(0.229, 0.224, 0.225)）；两侧一致。

## 一致性说明

- PC 参考（onnxruntime）与板端使用**完全相同的**预处理与图片顺序；
- 对比的是**模型原始输出**（logits，不含 softmax），指标只反映编译精度本身。
