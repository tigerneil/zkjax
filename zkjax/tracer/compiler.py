"""Automatic JAX-to-ZKCircuit compiler via `jax.make_jaxpr`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import jax
try:
    from jax.extend.core import ClosedJaxpr, Jaxpr, Literal, Var
except ImportError:
    from jax.core import ClosedJaxpr, Jaxpr, Literal, Var  # type: ignore[attr-defined]
import jax.numpy as jnp
import numpy as np

from zkjax.proofs.gkr import CircuitGate, ZKCircuit
from zkjax.quantization import QuantConfig

_SUPPORTED_NAMED_ACTIVATIONS = frozenset(
    {"relu", "gelu", "silu", "sigmoid", "tanh", "exp", "rsqrt", "reciprocal"}
)


def _key_path_to_str(path: tuple[Any, ...]) -> str:
    parts: list[str] = []
    for k in path:
        if hasattr(k, "key"):
            parts.append(str(k.key))
        elif hasattr(k, "idx"):
            parts.append(str(k.idx))
        elif hasattr(k, "name"):
            parts.append(str(k.name))
        else:
            parts.append(str(k).strip(".[].'\""))
    return ".".join(parts) if parts else "root"


@dataclass
class CompiledZKModel:
    """Result of compiling a JAX function and parameters into a `ZKCircuit`."""

    circuit: ZKCircuit
    quantized_weights: dict[str, jax.Array]
    out_treedef: Any


def _detect_inline_gelu(eqns: list[Any], idx: int) -> tuple[bool, Var | None, Var | None, int]:
    """Detect un-jitted `jax.nn.gelu(x)` 8-equation tanh approximation pattern."""
    if idx + 7 >= len(eqns):
        return False, None, None, idx
    names = [eqns[idx + k].primitive.name for k in range(8)]
    if names == [
        "integer_pow",
        "mul",
        "add",
        "mul",
        "tanh",
        "add",
        "mul",
        "mul",
    ] and eqns[idx].params.get("y") == 3:
        in_var = eqns[idx].invars[0]
        out_var = eqns[idx + 7].outvars[0]
        return True, in_var, out_var, idx + 8
    return False, None, None, idx


def _extract_jit_activation_name(eqn: Any) -> str | None:
    """Check if a `jit`, `pjit`, or `custom_jvp_call` equation represents a named activation."""
    prim = eqn.primitive.name
    if prim in ("jit", "pjit"):
        name = eqn.params.get("name", "")
        if name in _SUPPORTED_NAMED_ACTIVATIONS:
            return name
    if prim == "custom_jvp_call":
        call_jaxpr: ClosedJaxpr | None = eqn.params.get("call_jaxpr")
        if call_jaxpr is not None:
            for inner_eq in call_jaxpr.jaxpr.eqns:
                name = inner_eq.params.get("name", "")
                if name in _SUPPORTED_NAMED_ACTIVATIONS:
                    return name
                if inner_eq.primitive.name == "max":
                    return "relu"
    return None


def _norm_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    return (1,) if len(shape) == 0 else tuple(shape)


def compile_jax_to_zk_circuit(
    fn: Callable[..., Any],
    params: Any,
    *sample_inputs: jax.Array,
    quant_config: QuantConfig | None = None,
) -> CompiledZKModel:
    """Trace a standard JAX function `fn(params, *inputs)` into a verifiable `ZKCircuit`."""
    qcfg = quant_config or QuantConfig()
    closed_jaxpr: ClosedJaxpr = jax.make_jaxpr(fn)(params, *sample_inputs)

    param_leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(params)
    input_leaves, _ = jax.tree_util.tree_flatten(sample_inputs)
    _, out_treedef = jax.tree_util.tree_flatten(
        jax.eval_shape(fn, params, *sample_inputs)
    )

    var_to_wire: dict[Var, str] = {}
    wire_shapes: dict[str, tuple[int, ...]] = {}
    weight_wires: list[str] = []
    input_wires: list[str] = []
    quantized_weights: dict[str, jax.Array] = {}

    # Map closed constants
    for idx, (c_var, c_val) in enumerate(
        zip(closed_jaxpr.jaxpr.constvars, closed_jaxpr.consts)
    ):
        w_name = f"const:{idx}"
        c_arr = jnp.asarray(c_val)
        if c_arr.ndim == 0:
            c_arr = c_arr.reshape(1)
        var_to_wire[c_var] = w_name
        wire_shapes[w_name] = tuple(c_arr.shape)
        weight_wires.append(w_name)
        quantized_weights[w_name] = qcfg.quantize(c_arr)

    # Map parameter invars and input invars
    num_params = len(param_leaves_with_path)
    for idx, (path, leaf_val) in enumerate(param_leaves_with_path):
        invar = closed_jaxpr.jaxpr.invars[idx]
        p_name = f"param:{_key_path_to_str(path)}"
        p_arr = jnp.asarray(leaf_val)
        if p_arr.ndim == 0:
            p_arr = p_arr.reshape(1)
        var_to_wire[invar] = p_name
        wire_shapes[p_name] = tuple(p_arr.shape)
        weight_wires.append(p_name)
        quantized_weights[p_name] = qcfg.quantize(p_arr)

    for idx in range(len(input_leaves)):
        invar = closed_jaxpr.jaxpr.invars[num_params + idx]
        in_name = f"in:{idx}"
        var_to_wire[invar] = in_name
        wire_shapes[in_name] = _norm_shape(tuple(invar.aval.shape))
        input_wires.append(in_name)

    gates: list[CircuitGate] = []
    wire_counter = 0

    def new_wire(prefix: str = "w") -> str:
        nonlocal wire_counter
        name = f"{prefix}_{wire_counter}"
        wire_counter += 1
        return name

    def emit_literal_wire(val: float | jax.Array) -> str:
        c_name = new_wire("lit")
        arr = jnp.atleast_1d(jnp.asarray(val))
        weight_wires.append(c_name)
        quantized_weights[c_name] = qcfg.quantize(arr)
        wire_shapes[c_name] = tuple(arr.shape)
        return c_name

    def resolve_atom(atom: Any) -> str:
        if isinstance(atom, Var):
            return var_to_wire[atom]
        if isinstance(atom, Literal):
            return emit_literal_wire(atom.val)
        raise TypeError(f"Unsupported jaxpr atom: {atom}")

    def emit_mul_rescaled(lhs_w: str, rhs_w: str, out_shape: tuple[int, ...]) -> str:
        raw_w = new_wire("mul_raw")
        gates.append(
            CircuitGate(
                gate_id=len(gates),
                op="mul",
                inputs=(lhs_w, rhs_w),
                output=raw_w,
            )
        )
        wire_shapes[raw_w] = out_shape
        rescaled_w = new_wire("mul")
        gates.append(
            CircuitGate(
                gate_id=len(gates),
                op="rescale",
                inputs=(raw_w,),
                output=rescaled_w,
            )
        )
        wire_shapes[rescaled_w] = out_shape
        return rescaled_w

    def lower_jaxpr(jpr: Jaxpr) -> None:
        eqns = jpr.eqns
        i = 0
        while i < len(eqns):
            # 1. Check for un-jitted 8-op `jax.nn.gelu` subgraph
            is_gelu, g_in, g_out, next_i = _detect_inline_gelu(eqns, i)
            if is_gelu and g_in is not None and g_out is not None:
                in_w = resolve_atom(g_in)
                out_w = new_wire("gelu")
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op="activation",
                        inputs=(in_w,),
                        output=out_w,
                        params={"kind": "gelu"},
                    )
                )
                wire_shapes[out_w] = wire_shapes[in_w]
                var_to_wire[g_out] = out_w
                i = next_i
                continue

            eqn = eqns[i]
            prim = eqn.primitive.name

            # 2. Check for named JIT / custom_jvp activations (relu, gelu, silu, sigmoid, tanh, exp, rsqrt, reciprocal)
            act_name = _extract_jit_activation_name(eqn)
            if act_name is not None:
                in_w = resolve_atom(eqn.invars[0])
                out_w = new_wire(act_name)
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op="activation",
                        inputs=(in_w,),
                        output=out_w,
                        params={"kind": act_name},
                    )
                )
                wire_shapes[out_w] = wire_shapes[in_w]
                var_to_wire[eqn.outvars[0]] = out_w
                i += 1
                continue

            # 3. Inline generic jit / pjit / custom_jvp_call sub-jaxprs
            if prim in ("jit", "pjit", "custom_jvp_call"):
                sub_closed = eqn.params.get("call_jaxpr") or eqn.params.get("jaxpr")
                sub_jpr = sub_closed.jaxpr if isinstance(sub_closed, ClosedJaxpr) else sub_closed
                for sub_in, outer_in in zip(sub_jpr.invars, eqn.invars):
                    resolved = resolve_atom(outer_in)
                    var_to_wire[sub_in] = resolved
                lower_jaxpr(sub_jpr)
                for sub_out, outer_out in zip(sub_jpr.outvars, eqn.outvars):
                    var_to_wire[outer_out] = resolve_atom(sub_out)
                i += 1
                continue

            # 4. Standard JAX primitives
            if prim == "dot_general":
                lhs_w = resolve_atom(eqn.invars[0])
                rhs_w = resolve_atom(eqn.invars[1])
                out_s = _norm_shape(tuple(eqn.outvars[0].aval.shape))
                raw_w = new_wire("matmul_raw")
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op="matmul",
                        inputs=(lhs_w, rhs_w),
                        output=raw_w,
                    )
                )
                wire_shapes[raw_w] = out_s
                rescaled_w = new_wire("matmul")
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op="rescale",
                        inputs=(raw_w,),
                        output=rescaled_w,
                    )
                )
                wire_shapes[rescaled_w] = out_s
                var_to_wire[eqn.outvars[0]] = rescaled_w

            elif prim in ("add", "sub"):
                lhs_w = resolve_atom(eqn.invars[0])
                rhs_w = resolve_atom(eqn.invars[1])
                out_s = jnp.broadcast_shapes(wire_shapes[lhs_w], wire_shapes[rhs_w])
                out_w = new_wire(prim)
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op=prim,
                        inputs=(lhs_w, rhs_w),
                        output=out_w,
                    )
                )
                wire_shapes[out_w] = out_s
                var_to_wire[eqn.outvars[0]] = out_w

            elif prim == "neg":
                in_w = resolve_atom(eqn.invars[0])
                out_w = new_wire("neg")
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op="scalar_mul",
                        inputs=(in_w,),
                        output=out_w,
                        params={"scalar": qcfg.field.modulus - 1},
                    )
                )
                wire_shapes[out_w] = wire_shapes[in_w]
                var_to_wire[eqn.outvars[0]] = out_w

            elif prim == "mul":
                lhs_w = resolve_atom(eqn.invars[0])
                rhs_w = resolve_atom(eqn.invars[1])
                out_s = jnp.broadcast_shapes(wire_shapes[lhs_w], wire_shapes[rhs_w])
                var_to_wire[eqn.outvars[0]] = emit_mul_rescaled(lhs_w, rhs_w, out_s)

            elif prim == "div":
                lhs_atom, rhs_atom = eqn.invars[0], eqn.invars[1]
                lhs_w = resolve_atom(lhs_atom)
                if isinstance(rhs_atom, Literal):
                    inv_w = emit_literal_wire(1.0 / float(rhs_atom.val))
                else:
                    rhs_w = resolve_atom(rhs_atom)
                    inv_w = new_wire("reciprocal")
                    gates.append(
                        CircuitGate(
                            gate_id=len(gates),
                            op="activation",
                            inputs=(rhs_w,),
                            output=inv_w,
                            params={"kind": "reciprocal"},
                        )
                    )
                    wire_shapes[inv_w] = wire_shapes[rhs_w]
                out_s = jnp.broadcast_shapes(wire_shapes[lhs_w], wire_shapes[inv_w])
                var_to_wire[eqn.outvars[0]] = emit_mul_rescaled(lhs_w, inv_w, out_s)

            elif prim == "integer_pow":
                p_exp = int(eqn.params.get("y", 1))
                in_w = resolve_atom(eqn.invars[0])
                if p_exp == 1:
                    var_to_wire[eqn.outvars[0]] = in_w
                elif p_exp == 2:
                    var_to_wire[eqn.outvars[0]] = emit_mul_rescaled(
                        in_w, in_w, wire_shapes[in_w]
                    )
                elif p_exp == -1:
                    out_w = new_wire("reciprocal")
                    gates.append(
                        CircuitGate(
                            gate_id=len(gates),
                            op="activation",
                            inputs=(in_w,),
                            output=out_w,
                            params={"kind": "reciprocal"},
                        )
                    )
                    wire_shapes[out_w] = wire_shapes[in_w]
                    var_to_wire[eqn.outvars[0]] = out_w
                else:
                    raise NotImplementedError(
                        f"Unsupported integer_pow exponent y={p_exp} in ZK circuit."
                    )

            elif prim == "transpose":
                perm = tuple(eqn.params.get("permutation", ()))
                in_w = resolve_atom(eqn.invars[0])
                if perm in ((0,), (0, 1)):
                    var_to_wire[eqn.outvars[0]] = in_w
                elif perm == (1, 0):
                    in_s = wire_shapes[in_w]
                    out_w = new_wire("transpose")
                    gates.append(
                        CircuitGate(
                            gate_id=len(gates),
                            op="transpose",
                            inputs=(in_w,),
                            output=out_w,
                        )
                    )
                    wire_shapes[out_w] = (in_s[1], in_s[0])
                    var_to_wire[eqn.outvars[0]] = out_w
                else:
                    raise NotImplementedError(
                        f"Only 2D transpose (1, 0) is supported in ZK circuit, got {perm}."
                    )

            elif prim == "reduce_sum":
                axes = tuple(eqn.params.get("axes", ()))
                in_w = resolve_atom(eqn.invars[0])
                in_s = wire_shapes[in_w]
                if axes != (len(in_s) - 1,):
                    raise NotImplementedError(
                        f"Only trailing-axis reduce_sum is supported in ZK circuit, got axes={axes} for shape {in_s}."
                    )
                out_w = new_wire("reduce_sum")
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op="reduce_sum",
                        inputs=(in_w,),
                        output=out_w,
                        params={"keepdims": False},
                    )
                )
                wire_shapes[out_w] = (1,) if len(in_s) == 1 else (in_s[0],)
                var_to_wire[eqn.outvars[0]] = out_w

            elif prim == "max":
                # Check if max(x, 0) -> ReLU
                a0, a1 = eqn.invars[0], eqn.invars[1]
                if isinstance(a1, Literal) and float(a1.val) == 0.0:
                    in_w = resolve_atom(a0)
                elif isinstance(a0, Literal) and float(a0.val) == 0.0:
                    in_w = resolve_atom(a1)
                else:
                    raise NotImplementedError("Only max(x, 0) [ReLU] is supported in ZK circuit.")
                out_w = new_wire("relu")
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op="activation",
                        inputs=(in_w,),
                        output=out_w,
                        params={"kind": "relu"},
                    )
                )
                wire_shapes[out_w] = wire_shapes[in_w]
                var_to_wire[eqn.outvars[0]] = out_w

            elif prim in ("logistic", "tanh", "erf", "exp", "rsqrt"):
                kind_map = {
                    "logistic": "sigmoid",
                    "tanh": "tanh",
                    "erf": "gelu",
                    "exp": "exp",
                    "rsqrt": "rsqrt",
                }
                kind = kind_map[prim]
                in_w = resolve_atom(eqn.invars[0])
                out_w = new_wire(kind)
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op="activation",
                        inputs=(in_w,),
                        output=out_w,
                        params={"kind": kind},
                    )
                )
                wire_shapes[out_w] = wire_shapes[in_w]
                var_to_wire[eqn.outvars[0]] = out_w

            elif prim == "broadcast_in_dim":
                in_w = resolve_atom(eqn.invars[0])
                cur_s = wire_shapes[in_w]
                target_s = _norm_shape(tuple(eqn.outvars[0].aval.shape))
                bdims = tuple(eqn.params.get("broadcast_dimensions", ()))
                if len(cur_s) == 1 and cur_s != (1,) and len(target_s) == 2 and bdims == (0,):
                    col_w = new_wire("expand_col")
                    gates.append(
                        CircuitGate(
                            gate_id=len(gates),
                            op="expand_col",
                            inputs=(in_w,),
                            output=col_w,
                        )
                    )
                    wire_shapes[col_w] = (cur_s[0], 1)
                    var_to_wire[eqn.outvars[0]] = col_w
                else:
                    var_to_wire[eqn.outvars[0]] = in_w

            elif prim in ("reshape", "squeeze"):
                in_w = resolve_atom(eqn.invars[0])
                cur_s = wire_shapes[in_w]
                target_s = _norm_shape(tuple(eqn.outvars[0].aval.shape))
                if cur_s == target_s or (cur_s in ((1,), (1, 1)) and target_s in ((1,), (1, 1))):
                    var_to_wire[eqn.outvars[0]] = in_w
                elif len(cur_s) == 1 and target_s == (cur_s[0], 1):
                    col_w = new_wire("expand_col")
                    gates.append(
                        CircuitGate(
                            gate_id=len(gates),
                            op="expand_col",
                            inputs=(in_w,),
                            output=col_w,
                        )
                    )
                    wire_shapes[col_w] = target_s
                    var_to_wire[eqn.outvars[0]] = col_w
                elif len(cur_s) == 2 and cur_s[1] == 1 and target_s == (cur_s[0],):
                    sq_w = new_wire("squeeze_col")
                    gates.append(
                        CircuitGate(
                            gate_id=len(gates),
                            op="squeeze_col",
                            inputs=(in_w,),
                            output=sq_w,
                        )
                    )
                    wire_shapes[sq_w] = target_s
                    var_to_wire[eqn.outvars[0]] = sq_w
                else:
                    var_to_wire[eqn.outvars[0]] = in_w

            elif prim == "convert_element_type":
                var_to_wire[eqn.outvars[0]] = resolve_atom(eqn.invars[0])

            elif prim == "slice":
                in_w = resolve_atom(eqn.invars[0])
                in_s = wire_shapes[in_w]
                starts = tuple(int(s) for s in eqn.params.get("start_indices", ()))
                limits = tuple(int(l) for l in eqn.params.get("limit_indices", ()))
                strides = eqn.params.get("strides")
                if strides is not None and any(st not in (None, 1) for st in strides):
                    raise NotImplementedError(
                        f"Strided slice is not supported in ZK circuit, got strides={strides}."
                    )
                if starts == (0,) * len(in_s) and limits == in_s:
                    var_to_wire[eqn.outvars[0]] = in_w
                elif len(in_s) == 2 and starts[0] == 0 and limits[0] == in_s[0]:
                    start_c, limit_c = starts[1], limits[1]
                    width = limit_c - start_c
                    if width < 1 or (width & (width - 1)) != 0 or (start_c % width) != 0:
                        raise NotImplementedError(
                            f"slice_cols requires aligned power-of-2 width, got [{start_c}:{limit_c}]."
                        )
                    out_w = new_wire("slice_cols")
                    gates.append(
                        CircuitGate(
                            gate_id=len(gates),
                            op="slice_cols",
                            inputs=(in_w,),
                            output=out_w,
                            params={"start": start_c, "width": width},
                        )
                    )
                    wire_shapes[out_w] = (in_s[0], width)
                    var_to_wire[eqn.outvars[0]] = out_w
                elif len(in_s) == 1:
                    start_c, limit_c = starts[0], limits[0]
                    width = limit_c - start_c
                    if width < 1 or (width & (width - 1)) != 0 or (start_c % width) != 0:
                        raise NotImplementedError(
                            f"1D slice_cols requires aligned power-of-2 width, got [{start_c}:{limit_c}]."
                        )
                    out_w = new_wire("slice_cols")
                    gates.append(
                        CircuitGate(
                            gate_id=len(gates),
                            op="slice_cols",
                            inputs=(in_w,),
                            output=out_w,
                            params={"start": start_c, "width": width},
                        )
                    )
                    wire_shapes[out_w] = (width,)
                    var_to_wire[eqn.outvars[0]] = out_w
                else:
                    raise NotImplementedError(
                        f"Only aligned column slice is supported in ZK circuit, got starts={starts}, limits={limits}, shape={in_s}."
                    )

            elif prim == "concatenate":
                in_ws = [resolve_atom(iv) for iv in eqn.invars]
                in_shapes = [wire_shapes[w] for w in in_ws]
                ndim = len(in_shapes[0])
                dim = int(eqn.params.get("dimension", -1))
                if dim < 0:
                    dim += ndim
                width = in_shapes[0][-1]
                if (
                    dim != ndim - 1
                    or any(s != in_shapes[0] for s in in_shapes)
                    or width < 2
                    or (width & (width - 1)) != 0
                ):
                    raise NotImplementedError(
                        f"concat_cols requires trailing-axis equal-shape power-of-2>=2 inputs, got shapes={in_shapes}, dim={dim}."
                    )
                out_w = new_wire("concat_cols")
                gates.append(
                    CircuitGate(
                        gate_id=len(gates),
                        op="concat_cols",
                        inputs=tuple(in_ws),
                        output=out_w,
                        params={"width": width},
                    )
                )
                wire_shapes[out_w] = _norm_shape(tuple(eqn.outvars[0].aval.shape))
                var_to_wire[eqn.outvars[0]] = out_w

            else:
                raise NotImplementedError(
                    f"Unsupported JAX primitive '{prim}' in ZK circuit compiler."
                )

            i += 1

    lower_jaxpr(closed_jaxpr.jaxpr)

    output_wires = [resolve_atom(ov) for ov in closed_jaxpr.jaxpr.outvars]
    circuit = ZKCircuit(
        input_wires=input_wires,
        weight_wires=weight_wires,
        output_wires=output_wires,
        gates=gates,
        quant_config=qcfg,
    )
    return CompiledZKModel(
        circuit=circuit,
        quantized_weights=quantized_weights,
        out_treedef=out_treedef,
    )
