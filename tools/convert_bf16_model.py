"""Convert the FP16-I/O-FP32 graph topology to BF16 with FP32 I/O retained."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto


def fp32_to_bf16_raw(raw: bytes) -> bytes:
    bits = np.frombuffer(raw, dtype="<u4").copy()
    # Round-to-nearest-even before retaining the high 16 bits.
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype("<u2").tobytes()


def fp16_to_bf16_raw(raw: bytes) -> bytes:
    values = np.frombuffer(raw, dtype="<f2").astype("<f4")
    return fp32_to_bf16_raw(values.tobytes())


def convert_graph(graph: onnx.GraphProto, fp32_initializers: dict[str, onnx.TensorProto]) -> None:
    for initializer in graph.initializer:
        if initializer.data_type != TensorProto.FLOAT16:
            continue
        original = fp32_initializers.get(initializer.name)
        initializer.data_type = TensorProto.BFLOAT16
        if original is not None and original.data_type == TensorProto.FLOAT and original.raw_data:
            initializer.raw_data = fp32_to_bf16_raw(original.raw_data)
        else:
            initializer.raw_data = fp16_to_bf16_raw(initializer.raw_data)

    for value in [*graph.input, *graph.output, *graph.value_info]:
        if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.BFLOAT16

    for node in graph.node:
        for attribute in node.attribute:
            if attribute.name == "to" and attribute.i == TensorProto.FLOAT16:
                attribute.i = TensorProto.BFLOAT16
            if attribute.HasField("t") and attribute.t.data_type == TensorProto.FLOAT16:
                attribute.t.data_type = TensorProto.BFLOAT16
                attribute.t.raw_data = fp16_to_bf16_raw(attribute.t.raw_data)
            if attribute.HasField("g"):
                convert_graph(attribute.g, fp32_initializers)
            for subgraph in attribute.graphs:
                convert_graph(subgraph, fp32_initializers)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fp32", type=Path)
    parser.add_argument("fp16_topology", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    original = onnx.load(args.fp32)
    model = onnx.load(args.fp16_topology)
    fp32_initializers = {item.name: item for item in original.graph.initializer}
    convert_graph(model.graph, fp32_initializers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    onnx.checker.check_model(args.output)
    print(f"Saved BF16 model: {args.output}")


if __name__ == "__main__":
    main()
