"""Explicit byte accounting for bounded persistent physical buffers."""

from collections.abc import Mapping
import ctypes

import torch


def _byte_address(buffer):
    if isinstance(buffer, bytearray):
        return ctypes.addressof(ctypes.c_char.from_buffer(buffer))
    # Read-only bytes need the CPython buffer pointer; no temporary copy is made.
    get_pointer = ctypes.pythonapi.PyBytes_AsString
    get_pointer.argtypes = [ctypes.py_object]
    get_pointer.restype = ctypes.c_void_p
    return get_pointer(buffer)


def _new_bytes(device, start, size, regions):
    """Return bytes outside the union of earlier regions on the same device."""
    end, overlaps, alias_of = start + size, [], None
    for previous_device, previous_start, previous_end, name in regions:
        if previous_device == device and start < previous_end and previous_start < end:
            overlaps.append((max(start, previous_start), min(end, previous_end)))
            if alias_of is None:
                alias_of = name
    covered, cursor = 0, start
    for left, right in sorted(overlaps):
        if right > cursor:
            covered += right - max(left, cursor)
            cursor = right
    return size - covered, alias_of


def state_ledger(buffers, budget_bytes):
    """Count complete Tensor/bytes/bytearray backing buffers, deduplicating aliases.

    Tensor views retain and charge the whole underlying untyped storage, including
    noncontiguous and zero-length views. Preallocated unused slots are charged.
    Scalar Python objects and nested containers cannot hide history for free:
    every persistent buffer must be explicitly named and use a supported type.
    This ledger measures payload storage bytes, not Python allocator overhead.
    Quantized tensors are unsupported because their quantizer metadata is separate
    from the exported payload storage. Bytearrays with retained or reserved excess
    capacity are also unsupported. Exact-capacity bytearrays omit the terminating
    NUL as allocator overhead; allocation-free empty bytearrays are valid.
    Address ranges also deduplicate distinct storage wrappers and overlapping CPU
    byte buffers. ``alias_of`` names the first overlap; partial overlap can still
    have nonzero ``counted_bytes``. External backing owners must be explicitly
    listed if their allocations extend beyond an exported Tensor storage.
    """
    if type(budget_bytes) is not int or budget_bytes < 0:
        raise ValueError("budget_bytes must be a nonnegative integer")
    if not isinstance(buffers, Mapping):
        raise TypeError("buffers must be an explicit name-to-buffer mapping")
    entries, regions = [], []
    total_bytes = 0
    for name, buffer in buffers.items():
        if not isinstance(name, str) or not name:
            raise ValueError("every persistent buffer needs a nonempty string name")
        if isinstance(buffer, torch.Tensor):
            if buffer.is_quantized:
                raise TypeError(f"{name}: quantized tensors have unsupported persistent quantizer metadata")
            if buffer.device.type == "meta" or buffer.layout != torch.strided:
                raise TypeError(f"{name}: only physically allocated strided tensors are supported")
            storage = buffer.untyped_storage()
            storage_bytes = storage.nbytes()
            device, address = str(buffer.device), storage.data_ptr()
            entry = {"name": name, "kind": "tensor", "dtype": str(buffer.dtype),
                     "device": str(buffer.device), "shape": list(buffer.shape),
                     "logical_bytes": buffer.numel() * buffer.element_size(),
                     "storage_bytes": storage_bytes}
        elif isinstance(buffer, (bytes, bytearray)):
            storage_bytes = len(buffer)
            if isinstance(buffer, bytearray):
                capacity = bytearray.__alloc__(buffer)
                if capacity != storage_bytes + 1 and not (storage_bytes == 0 and capacity == 0):
                    raise TypeError(f"{name}: bytearray has unsupported retained or reserved capacity")
            device, address = "cpu", _byte_address(buffer) if storage_bytes else 0
            entry = {"name": name, "kind": type(buffer).__name__,
                     "logical_bytes": storage_bytes, "storage_bytes": storage_bytes}
        else:
            raise TypeError(f"{name}: unsupported persistent object {type(buffer).__name__}")
        if storage_bytes and not address:
            raise TypeError(f"{name}: physical storage address is unavailable")
        counted_bytes, alias_of = _new_bytes(device, address, storage_bytes, regions)
        entry.update(counted_bytes=counted_bytes, alias_of=alias_of)
        if storage_bytes:
            regions.append((device, address, address + storage_bytes, name))
        entries.append(entry)
        total_bytes += counted_bytes
    if total_bytes > budget_bytes:
        raise ValueError(f"persistent state uses {total_bytes} bytes, exceeding budget {budget_bytes}")
    return {"entries": entries, "total_bytes": total_bytes, "budget_bytes": budget_bytes,
            "unused_bytes": budget_bytes - total_bytes}
