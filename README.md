# pte-to-onnx

Convert ExecuTorch XNNPACK (`.pte`) models to standard ONNX without installing `executorch` or `torch`.

Directly parses the ExecuTorch Program FlatBuffer (`ET12`, including `eh00` extended headers, `segments`, `constant_segment`, `named_data`, and `DelegateCall`) and the embedded XNNPACK delegate graph (`XH00` / `XN01`) using `flatbuffers`, then emits a verified ONNX graph (default opset 17).

## Features

- **Zero `executorch` / `torch` dependency** — only needs `flatbuffers`, `numpy`, and `onnx`.
- **Two quantization export modes**:
  - `--quant fp32` (default): dequantizes `qcint8` / per-tensor quantized weights to FP32 `MatMul` / `Conv` for maximum runtime compatibility.
  - `--quant int8`: preserves 8-bit dynamic quantization via `DynamicQuantizeLinear` + `MatMulInteger` (nearly identical file size to the original `.pte`).
- **Quantization schemes**: `PerChannelQuant` (inline or `scale_buffer_idx`), `PerTensorQuant`, and `PerTokenDynamicQuant`.
- **Automatic validation**: runs `onnx.checker.check_model` before saving.

## Supported XNNPACK Operators

- Layout / indexing: `XNNStaticReshape`, `XNNStaticTranspose`, `XNNStaticSlice`, `XNNConcatenate2/3/4/5`
- Conv / linear / matmul: `XNNConv2d`, `XNNDepthwiseConv2d`, `XNNFullyConnected`, `XNNBatchMatrixMultiply`, `XNNConvert`
- Elementwise / activation / clamp: `XNNAdd`, `XNNSubtract`, `XNNMultiply`, `XNNDiv`, `XNNMaximum`, `XNNMinimum`, `XNNSigmoid`, `XNNSquareRoot`, `XNNExp`, `XNNLog`, `XNNNegate`, `XNNAbs`, `XNNTanh`, `XNNCopy`, `XNNFloor`, `XNNCeiling`, `XNNSin`, `XNNCos`, `XNNSoftmax`, `XNNClamp`
- Fused `output_min_max` bounds on any node are automatically emitted as trailing `Clip` nodes.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Export dequantized FP32 ONNX (default)
python pte_to_onnx.py model.pte -o model-fp32.onnx --quant fp32

# Export dynamic INT8 ONNX (DynamicQuantizeLinear + MatMulInteger)
python pte_to_onnx.py model.pte -o model-int8.onnx --quant int8

# Specify custom ONNX opset version (default: 17)
python pte_to_onnx.py model.pte -o model.onnx --opset 17
```

## Example Benchmark (`nla-t-v3.pte`)

Converted from [`cwuom/NeriPlayer`](https://github.com/cwuom/NeriPlayer) `lyric-alignment-v3` (`nla-t-v3.pte`, 2.34 MB, input `[1, 80, 2000]` → output `[1, 1000, 128]`):

| Mode | Output Size | Nodes | 1-thread CPU Latency (ORT) |
|---|---:|---:|---:|
| `fp32` | 7.47 MB | 648 | 54.4 ms |
| `int8` | 2.28 MB | 844 | 45.6 ms |

FP32 vs INT8 parity on fixed random mel input:
- `mean_abs_diff`: `0.03383`, `max_abs_diff`: `0.2068`
- `top1_agree` (first 127 classes): **100.00%**
- `voicing_sign_agree` (column 127): **97.50%**

## Limitations

- Targets models lowered to a **single `XnnpackBackend` delegate subgraph**.
- Does not include pre-trained weights; bring your own `.pte` file.

## License

MIT
