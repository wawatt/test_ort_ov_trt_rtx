
# onnx

```python
import lightly_train

# 加载预训练的 LTDETRv2 实例分割模型 (ECViT-S+ backbone)
model = lightly_train.load_model("ltdetrv2-seg-m-coco")

# 导出到 ONNX
model.export_onnx(
    out="out/ltdetrv2_seg_m_coco/model.onnx",
    precision="fp32",         # FP16 减小体积，UHD 630 推理更快
    dynamic_batch_size=False,  # 固定 batch=1
    opset_version=19
)
```