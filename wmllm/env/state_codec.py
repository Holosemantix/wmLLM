"""Portable simulator state and process-local restore points. No simulator imports."""

import base64
import math
from uuid import uuid4

import numpy as np


def require_bool(name, value):
    if type(value) is not bool:
        raise ValueError(f"Expected boolean {name}")
    return value


def _check_array(array):
    if array.dtype.hasobject or array.dtype.fields or not array.dtype.itemsize:
        raise ValueError("Unsupported state dtype")
    if array.dtype.kind in "fc" and not np.isfinite(array).all():
        raise ValueError("Non-finite state")


def encode_portable(value):
    if isinstance(value, (np.ndarray, np.generic)):
        _check_array(value)
        return {
            "$type": "scalar" if isinstance(value, np.generic) else "array",
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "data": base64.b64encode(value.tobytes()).decode("ascii"),
        }
    if isinstance(value, bytes):
        return {"$type": "bytes", "data": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (tuple, set)):
        return {"$type": type(value).__name__, "data": [encode_portable(x) for x in value]}
    if isinstance(value, list):
        return [encode_portable(x) for x in value]
    if isinstance(value, dict):
        if "$type" in value or not all(type(k) is str for k in value):
            return {"$type": "dict", "data": [encode_portable(pair) for pair in value.items()]}
        return {k: encode_portable(v) for k, v in value.items()}
    if type(value) is float and not math.isfinite(value):
        raise ValueError("Non-finite state")
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise TypeError(f"Unsupported state type {type(value)}")


def decode_portable(payload):
    if isinstance(payload, list):
        return [decode_portable(x) for x in payload]
    if not isinstance(payload, dict):
        if payload is None or type(payload) in (bool, int, float, str):
            return encode_portable(payload)
        raise TypeError("Expected JSON state")
    if "$type" not in payload:
        return {k: decode_portable(v) for k, v in payload.items()}
    kind = payload["$type"]
    keys = {"$type", "data"}
    if kind in ("scalar", "array"):
        keys.update(("shape", "dtype"))
    if payload.keys() != keys:
        raise ValueError("Invalid portable state fields")
    data = payload["data"]
    if kind in ("tuple", "set", "dict") and isinstance(data, list):
        return {"tuple": tuple, "set": set, "dict": dict}[kind](decode_portable(data))
    if kind not in ("scalar", "array", "bytes") or not isinstance(data, str):
        raise ValueError("Invalid portable state type")
    raw = base64.b64decode(data, validate=True)
    if kind == "bytes":
        return raw
    shape = payload["shape"]
    if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("Invalid state shape")
    dtype = np.dtype(payload["dtype"])
    if dtype.str != payload["dtype"] or dtype.hasobject or (kind == "scalar" and shape):
        raise ValueError("Invalid state dtype or scalar")
    array = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    _check_array(array)
    return array[()] if kind == "scalar" else array


class SnapshotStore:
    def __init__(self):
        self._items = {}

    def put(self, state_hash, payload):
        key = uuid4().hex
        self._items[key] = state_hash, payload
        return {"snapshot_id": key, "state_hash": state_hash}

    def get(self, snapshot_id, *, drop=False):
        if require_bool("drop", drop):
            return self._items.pop(snapshot_id)
        return self._items[snapshot_id]

    def clear(self):
        self._items.clear()

    @staticmethod
    def verify_hash(actual, expected):
        if not isinstance(expected, str) or not expected or actual != expected:
            raise RuntimeError("Restored state hash mismatch")
        return actual
