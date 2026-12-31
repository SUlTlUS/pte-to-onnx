#!/usr/bin/env python3
"""Convert an ExecuTorch XNNPACK (.pte) model to ONNX without needing executorch installed.

Parses the ExecuTorch Program FlatBuffer (ET12) and the embedded XNNPACK delegate graph
(XH00 / XN01) directly using `flatbuffers`, extracts weights from segments / named_data,
and translates all operators to standard ONNX (default opset 17).

Usage:
  python pte_to_onnx.py path/to/nla-t-v3.pte -o nla-t-v3-fp32.onnx --quant fp32
  python pte_to_onnx.py path/to/nla-t-v3.pte -o nla-t-v3-int8.onnx --quant int8
"""
from __future__ import annotations

import argparse
import math
import pathlib
import struct
from collections import Counter
from typing import Any

import numpy as np
import onnx
from flatbuffers import number_types as N
from flatbuffers.table import Table
from onnx import TensorProto, helper, numpy_helper

INVALID_ID = 0xFFFFFFFF
UINT64_MAX = 0xFFFFFFFFFFFFFFFF

# ExecuTorch ScalarType enum (schema/scalar_type.fbs)
ET_SCALAR_DTYPE = {
    0: np.uint8,    # BYTE
    1: np.int8,     # CHAR
    2: np.int16,    # SHORT
    3: np.int32,    # INT
    4: np.int64,    # LONG
    5: np.float16,  # HALF
    6: np.float32,  # FLOAT
    7: np.float64,  # DOUBLE
    11: np.bool_,   # BOOL
}

# XNNPACK XNNDatatype enum (backends/xnnpack/serialization/schema.fbs)
XNN_DTYPE = {
    1: np.float32,  # xnn_datatype_fp32
    2: np.float16,  # xnn_datatype_fp16
    3: np.int8,     # xnn_datatype_qint8
    4: np.uint8,    # xnn_datatype_quint8
    5: np.int32,    # xnn_datatype_qint32
    6: np.int8,     # xnn_datatype_qcint8
    7: np.int32,    # xnn_datatype_qcint32
    9: np.int8,     # xnn_datatype_qdint8
    12: np.int32,   # xnn_datatype_int32
}

XNODE_NAMES = [
    "NONE",
    "XNNAdd",
    "XNNFullyConnected",
    "XNNSoftmax",
    "XNNSigmoid",
    "XNNStaticTranspose",
    "XNNClamp",
    "XNNConv2d",
    "XNNDiv",
    "XNNStaticResizeBilinear2D",
    "XNNStaticConstantPad",
    "XNNAvgPooling2d",
    "XNNMinimum",
    "XNNDepthwiseConv2d",
    "XNNMaxPooling2d",
    "XNNMultiply",
    "XNNSubtract",
    "XNNFloor",
    "XNNConvert",
    "XNNGlobalAvgPooling2d",
    "XNNStaticReshape",
    "XNNArgMaxPooling2d",
    "XNNSquareRoot",
    "XNNCeiling",
    "XNNHardswish",
    "XNNLeakyReLU",
    "XNNMaximum",
    "XNNNegate",
    "XNNSquare",
    "XNNELU",
    "XNNAbs",
    "XNNPReLU",
    "XNNConcatenate2",
    "XNNConcatenate3",
    "XNNConcatenate4",
    "XNNStaticSlice",
    "XNNScaledDotProductAttention",
    "XNNBatchMatrixMultiply",
    "XNNConcatenate5",
    "XNNConvTranspose2d",
    "XNNReciprocalSquareRoot",
    "XNNLog",
    "XNNGelu",
    "XNNTanh",
    "XNNExp",
    "XNNSin",
    "XNNCopy",
    "XNNCos",
    "XNNApproxGelu",
    "XNNDepthToSpace2d",
    "XNNStaticMean",
    "XNNStaticMax",
]

# XNNPACK flag constants
XNN_FLAG_TRANSPOSE_WEIGHTS = 0x2
XNN_FLAG_TRANSPOSE_B = 0x2


# --- FlatBuffer helpers ---
def _rt(buf: bytes) -> Table:
    return Table(buf, struct.unpack_from("<I", buf, 0)[0])


def _fo(t: Table, idx: int) -> int:
    return t.Offset(4 + 2 * idx)


def _gtab(t: Table, idx: int) -> Table | None:
    o = _fo(t, idx)
    return Table(t.Bytes, t.Indirect(o + t.Pos)) if o else None


def _gtv(t: Table, idx: int) -> list[Table]:
    o = _fo(t, idx)
    if not o:
        return []
    n, v = t.VectorLen(o), t.Vector(o)
    return [Table(t.Bytes, t.Indirect(v + 4 * i)) for i in range(n)]


def _guv(t: Table, idx: int) -> list[int]:
    o = _fo(t, idx)
    if not o:
        return []
    n, v = t.VectorLen(o), t.Vector(o)
    return [struct.unpack_from("<I", t.Bytes, v + 4 * i)[0] for i in range(n)]


def _giv(t: Table, idx: int) -> list[int]:
    o = _fo(t, idx)
    if not o:
        return []
    n, v = t.VectorLen(o), t.Vector(o)
    return [struct.unpack_from("<i", t.Bytes, v + 4 * i)[0] for i in range(n)]


def _gu64v(t: Table, idx: int) -> list[int]:
    o = _fo(t, idx)
    if not o:
        return []
    n, v = t.VectorLen(o), t.Vector(o)
    return [struct.unpack_from("<Q", t.Bytes, v + 8 * i)[0] for i in range(n)]


def _gfv(t: Table, idx: int) -> list[float]:
    o = _fo(t, idx)
    if not o:
        return []
    n, v = t.VectorLen(o), t.Vector(o)
    return [struct.unpack_from("<f", t.Bytes, v + 4 * i)[0] for i in range(n)]


def _gbytes(t: Table, idx: int) -> bytes:
    o = _fo(t, idx)
    if not o:
        return b""
    n, v = t.VectorLen(o), t.Vector(o)
    return bytes(t.Bytes[v : v + n])


def _gstr(t: Table, idx: int) -> str:
    o = _fo(t, idx)
    return t.String(o + t.Pos).decode("utf-8") if o else ""


def _gs(t: Table, idx: int, ntype: Any, default: Any = 0) -> Any:
    o = _fo(t, idx)
    return t.Get(ntype, o + t.Pos) if o else default


def _parse_pte(data: bytes) -> dict[str, Any]:
    if data[4:8] != b"ET12":
        raise ValueError(f"Expected ExecuTorch ET12 magic at offset 4, got {data[4:8]!r}")

    seg_base = 0
    if data[8:12] == b"eh00":
        _magic, _hlen, _prog_sz, seg_base, _seg_sz = struct.unpack_from("<4sIQQQ", data, 8)

    prog = _rt(data)
    inline_consts = [_gbytes(b, 0) for b in _gtv(prog, 2)]
    inline_delegates = [_gbytes(d, 0) for d in _gtv(prog, 3)]
    segs = [(_gs(s, 0, N.Uint64Flags), _gs(s, 1, N.Uint64Flags)) for s in _gtv(prog, 4)]

    cseg = _gtab(prog, 5)
    cseg_info = None
    if cseg is not None:
        cseg_info = (_gs(cseg, 0, N.Uint32Flags), _gu64v(cseg, 1))

    named_blobs: dict[str, bytes] = {}
    for nd in _gtv(prog, 7):
        key = _gstr(nd, 0)
        sidx = _gs(nd, 1, N.Uint32Flags)
        soff, ssz = segs[sidx]
        named_blobs[key] = data[seg_base + soff : seg_base + soff + ssz]

    ep_list = _gtv(prog, 1)
    if not ep_list:
        raise ValueError("No ExecutionPlan found in .pte")
    ep = ep_list[0]
    ep_vals = _gtv(ep, 2)
    ep_inputs = set(_giv(ep, 3))
    ep_outputs = set(_giv(ep, 4))
    delegates = _gtv(ep, 7)

    # Find DelegateCall instruction
    chains = _gtv(ep, 5)
    delegate_calls = []
    for ch in chains:
        for ins in _gtv(ch, 2):
            if _gs(ins, 0, N.Uint8Flags) == 2:  # DelegateCall
                dc = _gtab(ins, 1)
                delegate_calls.append((_gs(dc, 0, N.Int32Flags), _giv(dc, 1)))
    if len(delegate_calls) != 1:
        raise ValueError(f"Expected exactly 1 DelegateCall (single XNNPACK subgraph), found {len(delegate_calls)}")

    del_idx, del_args = delegate_calls[0]
    del_tab = delegates[del_idx]
    del_id = _gstr(del_tab, 0)
    if del_id != "XnnpackBackend":
        raise ValueError(f"Unsupported delegate backend: {del_id!r}")

    proc = _gtab(del_tab, 1)
    loc = _gs(proc, 0, N.Int8Flags)
    pidx = _gs(proc, 1, N.Uint32Flags)
    if loc == 0:
        xnn_blob = inline_delegates[pidx]
    elif loc == 1:
        soff, ssz = segs[pidx]
        xnn_blob = data[seg_base + soff : seg_base + soff + ssz]
    else:
        raise ValueError(f"Unknown delegate DataLocation: {loc}")

    def read_ep_const(val_idx: int) -> tuple[bool, np.ndarray | None, list[int]]:
        ev = ep_vals[val_idx]
        vtype = _gs(ev, 0, N.Uint8Flags)
        if vtype != 5:  # KernelTypes::Tensor (1=Null,2=Int,3=Bool,4=Double,5=Tensor)
            raise ValueError(f"ExecutionPlan value {val_idx} is not a Tensor (val_type={vtype})")
        t = _gtab(ev, 1)
        st = _gs(t, 0, N.Int8Flags)
        sizes = _giv(t, 2)
        dbuf_idx = _gs(t, 5, N.Uint32Flags)
        if val_idx in ep_inputs or dbuf_idx == 0:
            return (val_idx in ep_inputs), None, sizes
        dtype = ET_SCALAR_DTYPE.get(st)
        if dtype is None:
            raise ValueError(f"Unsupported ExecuTorch ScalarType {st} for value {val_idx}")
        count = math.prod(sizes) if sizes else 1
        nbytes = count * np.dtype(dtype).itemsize
        if inline_consts:
            raw = inline_consts[dbuf_idx][:nbytes]
        elif cseg_info is not None:
            sidx, offs = cseg_info
            soff, _ssz = segs[sidx]
            start = seg_base + soff + offs[dbuf_idx]
            raw = data[start : start + nbytes]
        else:
            raise ValueError(f"No constant storage for value {val_idx}")
        arr = np.frombuffer(raw, dtype=dtype, count=count).copy().reshape(sizes)
        return False, arr, sizes

    return {
        "xnn_blob": xnn_blob,
        "named_blobs": named_blobs,
        "del_args": del_args,
        "ep_inputs": ep_inputs,
        "ep_outputs": ep_outputs,
        "read_ep_const": read_ep_const,
    }


def _parse_xnn_graph(blob: bytes, named_blobs: dict[str, bytes]) -> dict[str, Any]:
    if blob[4:8] != b"XH00":
        raise ValueError(f"Expected XH00 header inside XNNPACK delegate blob, got {blob[4:8]!r}")
    fb_off, fb_sz, cd_off = struct.unpack_from("<III", blob, 10)
    _cd_sz = struct.unpack_from("<Q", blob, 22)[0]
    xnn_buf = blob[fb_off : fb_off + fb_sz]
    if xnn_buf[4:8] != b"XN01":
        raise ValueError(f"Expected XN01 FlatBuffer identifier, got {xnn_buf[4:8]!r}")

    xg = _rt(xnn_buf)
    xnodes = _gtv(xg, 1)
    xvalues_raw = _gtv(xg, 2)
    in_ids = _guv(xg, 4)
    out_ids = _guv(xg, 5)
    cdata = _gtv(xg, 8)

    def read_xnn_const(buf_idx: int) -> bytes:
        entry = cdata[buf_idx]
        off = _gs(entry, 0, N.Uint64Flags)
        sz = _gs(entry, 1, N.Uint64Flags)
        nkey = _gstr(entry, 2)
        if nkey:
            return named_blobs[nkey]
        if off == UINT64_MAX:
            raise ValueError(f"constant_data[{buf_idx}] has neither offset nor named_key")
        return blob[cd_off + off : cd_off + off + sz]

    values: dict[int, dict[str, Any]] = {}
    for xv in xvalues_raw:
        ut = _gs(xv, 0, N.Uint8Flags)
        vt = _gtab(xv, 1)
        if ut == 1:  # XNNTensorValue
            tt = vt
            quant = None
        elif ut == 2:  # XNNQuantizedTensorValue
            tt = _gtab(vt, 0)
            qt = _gs(vt, 1, N.Uint8Flags)
            qp = _gtab(vt, 2)
            if qt == 1:  # PerChannelQuant
                scale_buf_idx = _gs(qp, 2, N.Uint32Flags)
                ch_dim = _gs(qp, 1, N.Int32Flags)
                num_scales = _gs(qp, 3, N.Uint32Flags)
                if scale_buf_idx > 0:
                    sraw = read_xnn_const(scale_buf_idx)
                    scale = np.frombuffer(sraw, dtype=np.float32).copy()
                    if num_scales > 0:
                        scale = scale[:num_scales]
                else:
                    scale = np.array(_gfv(qp, 0), dtype=np.float32)
                quant = {"kind": "per_channel", "scale": scale, "channel_dim": ch_dim}
            elif qt == 2:  # PerTensorQuant
                quant = {
                    "kind": "per_tensor",
                    "scale": float(_gs(qp, 0, N.Float32Flags)),
                    "zero_point": int(_gs(qp, 1, N.Int32Flags)),
                }
            elif qt == 3:  # PerTokenDynamicQuant
                quant = {"kind": "per_token_dyn", "num_nonbatch_dims": int(_gs(qp, 0, N.Int32Flags))}
            else:
                raise ValueError(f"Unsupported XNNQuantParams union type: {qt}")
        else:
            raise ValueError(f"Unsupported XValue union type: {ut}")

        vid = _gs(tt, 6, N.Uint32Flags)
        dt_code = _gs(tt, 0, N.Int16Flags)
        dims = _guv(tt, 2)
        cbuf = _gs(tt, 3, N.Uint32Flags)
        arr = None
        if cbuf > 0:
            dtype = XNN_DTYPE.get(dt_code)
            if dtype is None:
                raise ValueError(f"Unsupported XNNDatatype {dt_code} for constant value {vid}")
            raw = read_xnn_const(cbuf)
            count = math.prod(dims) if dims else 1
            arr = np.frombuffer(raw, dtype=dtype, count=count).copy().reshape(dims)

        values[vid] = {
            "id": vid,
            "dt_code": dt_code,
            "dims": dims,
            "external_id": _gs(tt, 4, N.Uint32Flags),
            "quant": quant,
            "data": arr,
        }

    return {
        "xnodes": xnodes,
        "values": values,
        "in_ids": in_ids,
        "out_ids": out_ids,
    }


def _np_to_onnx_dtype(dtype: np.dtype) -> int:
    mapping = {
        np.dtype(np.float32): TensorProto.FLOAT,
        np.dtype(np.float16): TensorProto.FLOAT16,
        np.dtype(np.int8): TensorProto.INT8,
        np.dtype(np.uint8): TensorProto.UINT8,
        np.dtype(np.int32): TensorProto.INT32,
        np.dtype(np.int64): TensorProto.INT64,
    }
    return mapping[np.dtype(dtype)]


def convert_pte_to_onnx(pte_path: pathlib.Path, out_path: pathlib.Path, quant: str = "fp32", opset: int = 17) -> dict[str, Any]:
    raw_bytes = pte_path.read_bytes()
    pte = _parse_pte(raw_bytes)
    xg = _parse_xnn_graph(pte["xnn_blob"], pte["named_blobs"])

    values = xg["values"]
    in_ids = xg["in_ids"]
    out_ids = xg["out_ids"]
    del_args = pte["del_args"]

    if len(del_args) != len(in_ids) + len(out_ids):
        raise ValueError(f"DelegateCall args ({len(del_args)}) != XNN inputs ({len(in_ids)}) + outputs ({len(out_ids)})")

    initializers: list[onnx.TensorProto] = []
    init_names: set[str] = set()
    nodes: list[onnx.NodeProto] = []
    op_counter: Counter[str] = Counter()
    name_map: dict[int, str] = {}
    dyn_quant_map: dict[int, tuple[str, str, str]] = {}  # vid -> (u8_name, scale_name, zp_name)
    graph_inputs: list[onnx.ValueInfoProto] = []
    graph_outputs: list[onnx.ValueInfoProto] = []
    tmp_idx = 0

    def new_tmp(prefix: str) -> str:
        nonlocal tmp_idx
        tmp_idx += 1
        return f"_{prefix}_{tmp_idx}"

    def add_init(name: str, arr: np.ndarray) -> str:
        if name not in init_names:
            initializers.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
            init_names.add(name)
        return name

    def get_name(vid: int) -> str:
        if vid in name_map:
            return name_map[vid]
        v = values[vid]
        nm = f"v_{vid}"
        name_map[vid] = nm
        if v["data"] is not None:
            add_init(nm, v["data"])
        return nm

    # Bind ExecuTorch DelegateCall inputs to XNNPACK input_ids via external_id
    true_input_vids = []
    for i, vid in enumerate(in_ids):
        ext_id = values[vid]["external_id"]
        if ext_id < len(del_args):
            ep_arg = del_args[ext_id]
        else:
            ep_arg = del_args[i]
        is_input, arr, ep_sizes = pte["read_ep_const"](ep_arg)
        xnn_dims = values[vid]["dims"]
        if ep_sizes != xnn_dims:
            # ExecuTorch represents 0-D scalars as [] while XNNPACK uses [1]
            if (ep_sizes == [] and xnn_dims == [1]) or (ep_sizes == [1] and xnn_dims == []):
                if arr is not None:
                    arr = arr.reshape(xnn_dims)
            else:
                raise ValueError(f"Shape mismatch binding EP arg {ep_arg} {ep_sizes} -> XNN input id {vid} (ext_id={ext_id}) {xnn_dims}")
        if is_input:
            true_input_vids.append(vid)
        else:
            assert arr is not None
            nm = f"v_{vid}"
            name_map[vid] = nm
            add_init(nm, arr)

    for k, vid in enumerate(true_input_vids):
        nm = "mel" if len(true_input_vids) == 1 else f"input_{k}"
        name_map[vid] = nm
        v = values[vid]
        dt = _np_to_onnx_dtype(XNN_DTYPE[v["dt_code"]])
        graph_inputs.append(helper.make_tensor_value_info(nm, dt, v["dims"]))

    # Pre-assign output names
    output_targets: dict[int, str] = {}
    for k, vid in enumerate(out_ids):
        nm = "output" if len(out_ids) == 1 else f"output_{k}"
        output_targets[vid] = nm
        name_map[vid] = nm
        v = values[vid]
        dt = _np_to_onnx_dtype(XNN_DTYPE[v["dt_code"]])
        graph_outputs.append(helper.make_tensor_value_info(nm, dt, v["dims"]))

    def emit(op_type: str, inputs: list[str], outputs: list[str], **attrs: Any) -> None:
        nodes.append(helper.make_node(op_type, inputs, outputs, **attrs))
        op_counter[op_type] += 1

    def maybe_clip(xnode: Table, node_out_name: str, is_final_out: bool) -> None:
        mm = _gtab(xnode, 3)
        if mm is None:
            return
        omin = float(_gs(mm, 0, N.Float32Flags))
        omax = float(_gs(mm, 1, N.Float32Flags))
        if not (math.isfinite(omin) or math.isfinite(omax)):
            return
        min_name = add_init(new_tmp("min"), np.array(omin, dtype=np.float32)) if math.isfinite(omin) else ""
        max_name = add_init(new_tmp("max"), np.array(omax, dtype=np.float32)) if math.isfinite(omax) else ""
        if is_final_out:
            # Caller passed a temp name for pre-clip output
            raise AssertionError("handled in node branch")
        # Not used directly; helper kept for clarity

    def emit_with_mm(xnode: Table, out_vid: int, op_type: str, inputs: list[str], **attrs: Any) -> None:
        out_name = get_name(out_vid)
        mm = _gtab(xnode, 3)
        has_clip = False
        omin, omax = -math.inf, math.inf
        if mm is not None:
            omin = float(_gs(mm, 0, N.Float32Flags))
            omax = float(_gs(mm, 1, N.Float32Flags))
            has_clip = math.isfinite(omin) or math.isfinite(omax)
        if has_clip:
            pre = new_tmp("preclip")
            emit(op_type, inputs, [pre], **attrs)
            clip_ins = [pre]
            clip_ins.append(add_init(new_tmp("min"), np.array(omin, dtype=np.float32)) if math.isfinite(omin) else "")
            if math.isfinite(omax):
                clip_ins.append(add_init(new_tmp("max"), np.array(omax, dtype=np.float32)))
            emit("Clip", clip_ins, [out_name])
        else:
            emit(op_type, inputs, [out_name], **attrs)

    def dequant_weight(vid: int) -> np.ndarray:
        v = values[vid]
        w = v["data"]
        assert w is not None, f"Missing weight data for value {vid}"
        q = v["quant"]
        if q is None:
            return w.astype(np.float32)
        if q["kind"] == "per_channel":
            scale = q["scale"].astype(np.float32)
            ch_dim = q["channel_dim"]
            shape = [1] * w.ndim
            shape[ch_dim] = -1
            return w.astype(np.float32) * scale.reshape(shape)
        if q["kind"] == "per_tensor":
            return (w.astype(np.float32) - q["zero_point"]) * np.float32(q["scale"])
        raise ValueError(f"Unsupported weight quant kind: {q['kind']}")

    for xnode in xg["xnodes"]:
        ut = _gs(xnode, 0, N.Uint8Flags)
        name = XNODE_NAMES[ut] if ut < len(XNODE_NAMES) else f"UNK_{ut}"
        nt = _gtab(xnode, 1)

        if name == "XNNStaticReshape":
            new_shape = np.array(_guv(nt, 1), dtype=np.int64)
            in_id = _gs(nt, 2, N.Uint32Flags)
            out_id = _gs(nt, 3, N.Uint32Flags)
            sname = add_init(new_tmp("shape"), new_shape)
            emit_with_mm(xnode, out_id, "Reshape", [get_name(in_id), sname])

        elif name == "XNNStaticTranspose":
            perm = _guv(nt, 1)
            in_id = _gs(nt, 2, N.Uint32Flags)
            out_id = _gs(nt, 3, N.Uint32Flags)
            emit_with_mm(xnode, out_id, "Transpose", [get_name(in_id)], perm=perm)

        elif name == "XNNStaticSlice":
            offsets = _guv(nt, 1)
            sizes = _guv(nt, 2)
            in_id = _gs(nt, 3, N.Uint32Flags)
            out_id = _gs(nt, 4, N.Uint32Flags)
            starts = np.array(offsets, dtype=np.int64)
            ends = np.array([o + s for o, s in zip(offsets, sizes)], dtype=np.int64)
            axes = np.arange(len(offsets), dtype=np.int64)
            emit_with_mm(
                xnode,
                out_id,
                "Slice",
                [
                    get_name(in_id),
                    add_init(new_tmp("starts"), starts),
                    add_init(new_tmp("ends"), ends),
                    add_init(new_tmp("axes"), axes),
                ],
            )

        elif name in ("XNNConv2d", "XNNDepthwiseConv2d"):
            pt = _gs(nt, 0, N.Uint32Flags)
            pr = _gs(nt, 1, N.Uint32Flags)
            pb = _gs(nt, 2, N.Uint32Flags)
            pl = _gs(nt, 3, N.Uint32Flags)
            sh = _gs(nt, 6, N.Uint32Flags)
            sw = _gs(nt, 7, N.Uint32Flags)
            dh = _gs(nt, 8, N.Uint32Flags)
            dw = _gs(nt, 9, N.Uint32Flags)
            groups = _gs(nt, 12, N.Uint32Flags)
            in_id = _gs(nt, 15, N.Uint32Flags)
            filt_id = _gs(nt, 16, N.Uint32Flags)
            bias_id = _gs(nt, 17, N.Uint32Flags)
            out_id = _gs(nt, 18, N.Uint32Flags)

            w = dequant_weight(filt_id)
            if name == "XNNConv2d":
                # [Cout, KH, KW, Cin/g] -> [Cout, Cin/g, KH, KW]
                w_nchw = np.transpose(w, (0, 3, 1, 2))
            else:
                # Depthwise: [1, KH, KW, Cout] -> [Cout, 1, KH, KW]
                w_nchw = np.transpose(w, (3, 0, 1, 2))
            w_name = add_init(new_tmp("conv_w"), w_nchw)

            x_nchw = new_tmp("nchw_in")
            emit("Transpose", [get_name(in_id)], [x_nchw], perm=[0, 3, 1, 2])
            conv_ins = [x_nchw, w_name]
            if bias_id != INVALID_ID:
                conv_ins.append(add_init(new_tmp("conv_b"), values[bias_id]["data"].astype(np.float32)))
            y_nchw = new_tmp("nchw_out")
            emit(
                "Conv",
                conv_ins,
                [y_nchw],
                pads=[pt, pl, pb, pr],
                strides=[sh, sw],
                dilations=[dh, dw],
                group=groups,
            )
            emit_with_mm(xnode, out_id, "Transpose", [y_nchw], perm=[0, 2, 3, 1])

        elif name == "XNNConvert":
            in_id = _gs(nt, 0, N.Uint32Flags)
            out_id = _gs(nt, 1, N.Uint32Flags)
            out_val = values[out_id]
            is_dyn_q = out_val["quant"] is not None and out_val["quant"]["kind"] == "per_token_dyn"
            if quant == "int8" and is_dyn_q:
                uq = new_tmp("dq_y")
                sc = new_tmp("dq_s")
                zp = new_tmp("dq_z")
                emit("DynamicQuantizeLinear", [get_name(in_id)], [uq, sc, zp])
                dyn_quant_map[out_id] = (uq, sc, zp)
                name_map[out_id] = uq
            else:
                # FP32 mode (or identity convert): alias directly
                name_map[out_id] = get_name(in_id)

        elif name == "XNNFullyConnected":
            in_id = _gs(nt, 0, N.Uint32Flags)
            filt_id = _gs(nt, 1, N.Uint32Flags)
            bias_id = _gs(nt, 2, N.Uint32Flags)
            out_id = _gs(nt, 3, N.Uint32Flags)
            flags = _gs(nt, 4, N.Uint32Flags)
            filt_val = values[filt_id]
            transpose_w = (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) == 0

            bias_arr = values[bias_id]["data"].astype(np.float32) if bias_id != INVALID_ID else None

            if quant == "int8" and in_id in dyn_quant_map and filt_val["quant"] is not None and filt_val["quant"]["kind"] == "per_channel":
                uq, x_scale, x_zp = dyn_quant_map[in_id]
                w_i8 = filt_val["data"].astype(np.int8)
                w_scale = filt_val["quant"]["scale"].astype(np.float32)
                if transpose_w:
                    w_i8 = np.transpose(w_i8, (1, 0))
                w_name = add_init(new_tmp("fc_w_i8"), w_i8)
                b_zp = add_init(new_tmp("fc_bzp"), np.array(0, dtype=np.int8))
                w_sc_name = add_init(new_tmp("fc_wsc"), w_scale.reshape(1, -1))
                mm_i32 = new_tmp("fc_i32")
                emit("MatMulInteger", [uq, w_name, x_zp, b_zp], [mm_i32])
                mm_f32 = new_tmp("fc_f32")
                emit("Cast", [mm_i32], [mm_f32], to=TensorProto.FLOAT)
                scaled_x = new_tmp("fc_sx")
                emit("Mul", [mm_f32, x_scale], [scaled_x])
                if bias_arr is not None:
                    scaled_xw = new_tmp("fc_sxw")
                    emit("Mul", [scaled_x, w_sc_name], [scaled_xw])
                    emit_with_mm(xnode, out_id, "Add", [scaled_xw, add_init(new_tmp("fc_b"), bias_arr)])
                else:
                    emit_with_mm(xnode, out_id, "Mul", [scaled_x, w_sc_name])
            else:
                w = dequant_weight(filt_id)
                if transpose_w:
                    w = np.transpose(w, (1, 0))
                w_name = add_init(new_tmp("fc_w"), w)
                if bias_arr is not None:
                    mm_out = new_tmp("fc_mm")
                    emit("MatMul", [get_name(in_id), w_name], [mm_out])
                    emit_with_mm(xnode, out_id, "Add", [mm_out, add_init(new_tmp("fc_b"), bias_arr)])
                else:
                    emit_with_mm(xnode, out_id, "MatMul", [get_name(in_id), w_name])

        elif name == "XNNBatchMatrixMultiply":
            i1 = _gs(nt, 0, N.Uint32Flags)
            i2 = _gs(nt, 1, N.Uint32Flags)
            out_id = _gs(nt, 2, N.Uint32Flags)
            flags = _gs(nt, 3, N.Uint32Flags)
            b_name = get_name(i2)
            if flags & XNN_FLAG_TRANSPOSE_B:
                rank = len(values[i2]["dims"])
                perm = list(range(rank))
                perm[-1], perm[-2] = perm[-2], perm[-1]
                b_t = new_tmp("bmm_bt")
                emit("Transpose", [b_name], [b_t], perm=perm)
                b_name = b_t
            emit_with_mm(xnode, out_id, "MatMul", [get_name(i1), b_name])

        elif name in ("XNNAdd", "XNNSubtract", "XNNMultiply", "XNNDiv", "XNNMaximum", "XNNMinimum"):
            op_map = {
                "XNNAdd": "Add",
                "XNNSubtract": "Sub",
                "XNNMultiply": "Mul",
                "XNNDiv": "Div",
                "XNNMaximum": "Max",
                "XNNMinimum": "Min",
            }
            i1 = _gs(nt, 0, N.Uint32Flags)
            i2 = _gs(nt, 1, N.Uint32Flags)
            out_id = _gs(nt, 2, N.Uint32Flags)
            emit_with_mm(xnode, out_id, op_map[name], [get_name(i1), get_name(i2)])

        elif name in ("XNNSigmoid", "XNNSquareRoot", "XNNExp", "XNNLog", "XNNNegate", "XNNAbs", "XNNTanh", "XNNCopy", "XNNFloor", "XNNCeiling", "XNNSin", "XNNCos"):
            op_map = {
                "XNNSigmoid": "Sigmoid",
                "XNNSquareRoot": "Sqrt",
                "XNNExp": "Exp",
                "XNNLog": "Log",
                "XNNNegate": "Neg",
                "XNNAbs": "Abs",
                "XNNTanh": "Tanh",
                "XNNCopy": "Identity",
                "XNNFloor": "Floor",
                "XNNCeiling": "Ceil",
                "XNNSin": "Sin",
                "XNNCos": "Cos",
            }
            in_id = _gs(nt, 0, N.Uint32Flags)
            out_id = _gs(nt, 1, N.Uint32Flags)
            emit_with_mm(xnode, out_id, op_map[name], [get_name(in_id)])

        elif name == "XNNSoftmax":
            in_id = _gs(nt, 0, N.Uint32Flags)
            out_id = _gs(nt, 1, N.Uint32Flags)
            emit_with_mm(xnode, out_id, "Softmax", [get_name(in_id)], axis=-1)

        elif name == "XNNClamp":
            in_id = _gs(nt, 0, N.Uint32Flags)
            out_id = _gs(nt, 1, N.Uint32Flags)
            mm = _gtab(xnode, 3)
            if mm is None:
                emit("Identity", [get_name(in_id)], [get_name(out_id)])
            else:
                omin = float(_gs(mm, 0, N.Float32Flags))
                omax = float(_gs(mm, 1, N.Float32Flags))
                clip_ins = [get_name(in_id)]
                clip_ins.append(add_init(new_tmp("min"), np.array(omin, dtype=np.float32)) if math.isfinite(omin) else "")
                if math.isfinite(omax):
                    clip_ins.append(add_init(new_tmp("max"), np.array(omax, dtype=np.float32)))
                emit("Clip", clip_ins, [get_name(out_id)])

        elif name in ("XNNConcatenate2", "XNNConcatenate3", "XNNConcatenate4", "XNNConcatenate5"):
            axis = _gs(nt, 0, N.Uint32Flags)
            slot_indices = [1, 2, 3, 4, 7]
            in_names = []
            for si in slot_indices:
                vid = _gs(nt, si, N.Uint32Flags, INVALID_ID)
                if vid != INVALID_ID and vid in values:
                    in_names.append(get_name(vid))
            out_id = _gs(nt, 5, N.Uint32Flags)
            emit_with_mm(xnode, out_id, "Concat", in_names, axis=axis)

        else:
            raise NotImplementedError(f"Unsupported XNNPACK operator: {name}")

    graph = helper.make_graph(nodes, pte_path.stem, graph_inputs, graph_outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = min(model.ir_version, 9)
    onnx.checker.check_model(model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    size_bytes = out_path.stat().st_size

    return {
        "inputs": [(vi.name, [d.dim_value for d in vi.type.tensor_type.shape.dim]) for vi in graph_inputs],
        "outputs": [(vi.name, [d.dim_value for d in vi.type.tensor_type.shape.dim]) for vi in graph_outputs],
        "num_nodes": len(nodes),
        "op_counts": dict(op_counter),
        "num_initializers": len(initializers),
        "size_bytes": size_bytes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert ExecuTorch XNNPACK .pte model to ONNX")
    ap.add_argument("pte", type=pathlib.Path, help="Input .pte file path")
    ap.add_argument("-o", "--out", type=pathlib.Path, required=True, help="Output .onnx file path")
    ap.add_argument("--quant", choices=("fp32", "int8"), default="fp32", help="Weight representation in ONNX (default: fp32)")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    args = ap.parse_args()

    info = convert_pte_to_onnx(args.pte, args.out, quant=args.quant, opset=args.opset)
    print(f"Converted {args.pte} -> {args.out} ({info['size_bytes'] / 1e6:.2f} MB, quant={args.quant})")
    print(f"  Inputs:  {info['inputs']}")
    print(f"  Outputs: {info['outputs']}")
    print(f"  Nodes:   {info['num_nodes']}, Initializers: {info['num_initializers']}")
    print(f"  Ops:     {info['op_counts']}")


if __name__ == "__main__":
    main()
