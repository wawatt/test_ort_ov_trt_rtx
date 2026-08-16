"""Create an NvTensorRTRTX-friendly FP16 variant while retaining FP32 I/O."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnxconverter_common import float16


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    model = onnx.load(args.input)
    converted = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=True,
        # Preserve FP16's actual finite range and subnormal floor. The
        # converter defaults to ±10,000 / 1e-7, which changes this model's
        # masking sentinel constants before TensorRT-RTX sees the graph.
        min_positive_val=5.960464477539063e-08,
        max_finite_val=65504.0,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, args.output)
    onnx.checker.check_model(args.output)
    print(f"Saved FP16 model: {args.output}")


if __name__ == "__main__":
    main()
