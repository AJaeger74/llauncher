#!/usr/bin/env python3
"""
llauncher – GGUF Utilities
"""

import os
import re
import struct
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any


def get_cpu_count() -> int:
    try:
        return max(1, os.cpu_count() or 1)
    except Exception:
        return 8


def _read_string_content(data: bytes, start: int, max_len: int = 256) -> tuple[str, int]:
    """Read string content until padding or next entry."""
    # Skip leading NUL bytes (padding after uint32 value)
    while start < len(data) and data[start] == 0:
        start += 1
    
    end = start
    while end < min(start + max_len, len(data)):
        if data[end] == 0:
            # Check for padding (4+ consecutive zeros)
            if end + 4 <= len(data) and data[end:end+4] == b'\x00\x00\x00\x00':
                break
        elif end + 8 <= len(data):
            # Check for next entry's key_len
            potential = struct.unpack('<Q', data[end:end+8])[0]
            if 1 <= potential <= 50:
                candidate = data[start:end]
                if len(candidate) > 0 and sum(1 for b in candidate if b != 0) / len(candidate) > 0.7:
                    break
        end += 1
    
    try:
        return data[start:end].decode('utf-8'), end
    except:
        return data[start:end].decode('latin-1'), end


def read_gguf_integer(path: str, key_name: str, min_val: int = 0, max_val: int = 10000000) -> Optional[int]:
    """Read an integer value from GGUF by key name.
    
    Supports uint32, uint64, int32. Validates the parsed value is within [min_val, max_val].
    """
    try:
        with open(path, "rb") as f:
            data = f.read(50 * 1024)
        
        if len(data) < 8 or data[0:4] != b"GGUF":
            return None
        
        idx = data.find(key_name.encode('utf-8'))
        if idx == -1:
            return None
        
        key_end = idx + len(key_name)
        
        # Try uint64 (type 3 in GGUF)
        if key_end + 12 <= len(data):
            type_byte = data[key_end:key_end+1][0]
            if type_byte == 3:
                val = struct.unpack('<Q', data[key_end+4:key_end+12])[0]
                if min_val <= val <= max_val:
                    return val
            else:
                # Try raw uint64 without type check
                val = struct.unpack('<Q', data[key_end+4:key_end+12])[0]
                if min_val <= val <= max_val:
                    return val
        
        # Try uint32 (type 2)
        if key_end + 8 <= len(data):
            val = struct.unpack('<I', data[key_end+4:key_end+8])[0]
            if min_val <= val <= max_val:
                return val
            
            # Try int32 (type 6)
            val = struct.unpack('<i', data[key_end+4:key_end+8])[0]
            if min_val <= val <= max_val:
                return val
        
        return None
    except Exception:
        return None


def read_gguf_float(path: str, key_name: str) -> Optional[float]:
    """Read a float32 value from GGUF by key name."""
    try:
        with open(path, "rb") as f:
            data = f.read(50 * 1024)
        
        if len(data) < 8 or data[0:4] != b"GGUF":
            return None
        
        idx = data.find(key_name.encode('utf-8'))
        if idx == -1:
            return None
        
        key_end = idx + len(key_name)
        
        # Try float32 (type 1)
        if key_end + 8 <= len(data):
            type_byte = data[key_end:key_end+1][0]
            if type_byte == 1:
                return struct.unpack('<f', data[key_end+4:key_end+8])[0]
            else:
                # Try raw float32
                val = struct.unpack('<f', data[key_end+4:key_end+8])[0]
                if 0 < val < 1e10:
                    return val
        
        return None
    except Exception:
        return None


def read_gguf_context_length(path: str) -> Optional[int]:
    """Find context_length using direct search with architecture-specific handling."""
    try:
        with open(path, "rb") as f:
            data = f.read(50 * 1024)
        
        if len(data) < 8 or data[0:4] != b"GGUF":
            return None
        
        # Try multiple key patterns for different architectures
        patterns = [
            b"context_length",           # General
            b"general.context_length",   # Standard location
            b"nemotron_h_moe.context_length",  # Nemotron models
            b"seq_length",               # Alternative name
        ]
        
        for key in patterns:
            idx = data.find(key)
            if idx == -1:
                continue
            
            key_end = idx + len(key)
            
            # Try uint64 first (most common in GGUF v3)
            if key_end + 12 <= len(data):
                val_u64 = struct.unpack('<Q', data[key_end+4:key_end+12])[0]
                if 1024 <= val_u64 <= 10000000:
                    return val_u64
            
            # Try uint32
            if key_end + 8 <= len(data):
                val_u32 = struct.unpack('<I', data[key_end+4:key_end+8])[0]
                if 1024 <= val_u32 <= 10000000:
                    return val_u32
                
                # Try int32
                val_i32 = struct.unpack('<i', data[key_end+4:key_end+8])[0]
                if 1024 <= val_i32 <= 10000000:
                    return val_i32
        
        return None
    except Exception:
        return None


def read_gguf_string_value(path: str, key_name: str) -> Optional[str]:
    """Read a string metadata value by key name.
    
    Handles both standard GGUF v3 format and non-standard variants
    (e.g., Nemotron models with extra padding).
    """
    try:
        with open(path, "rb") as f:
            data = f.read(50 * 1024)
        
        if len(data) < 8 or data[0:4] != b"GGUF":
            return None
        
        idx = data.find(key_name.encode('utf-8'))
        if idx == -1:
            return None
        
        key_end = idx + len(key_name)
        type_byte = data[key_end:key_end+1][0]  # Single byte type indicator
        
        # Standard GGUF v3 string format (type 5)
        if type_byte == 5:
            str_len = struct.unpack('<Q', data[key_end+4:key_end+12])[0]
            return data[key_end+12:key_end+12+str_len].decode('utf-8')
        
        # Nemotron-style format (type 8): uint32 length + padding + string
        elif type_byte == 8:
            str_len = struct.unpack('<I', data[key_end+4:key_end+8])[0]
            
            # Try multiple offsets to find actual string content
            for offset in range(8, min(20, key_end + 8 + str_len + 1)):
                candidate_start = key_end + offset
                if candidate_start + str_len > len(data):
                    continue
                
                try:
                    candidate = data[candidate_start:candidate_start+str_len]
                    s = candidate.decode('utf-8')
                    # Validate: should start with printable characters, not nulls
                    if s and (s[0].isalnum() or s[0] in '-_'):
                        return s
                except:
                    continue
            
            return None
        
        elif type_byte == 0 or type_byte > 10:
            # Handle corrupted/missing type byte - scan for valid string length
            for offset in range(4, 20):
                if key_end + offset + 4 > len(data):
                    continue
                
                potential_len = struct.unpack('<I', data[key_end+offset:key_end+offset+4])[0]
                if 1 <= potential_len <= 256:
                    for str_offset in range(8, min(24, key_end + offset + 4 + potential_len)):
                        candidate_start = key_end + offset + str_offset
                        if candidate_start + potential_len > len(data):
                            continue
                        
                        try:
                            candidate = data[candidate_start:candidate_start+potential_len]
                            s = candidate.decode('utf-8')
                            if s and (s[0].isalnum() or s[0] in '-_'):
                                return s
                        except:
                            continue
                    break  # First valid length found, don't try other offsets
            
            return None
        
        return None
    except Exception:
        return None


def format_size(bytes_size: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(bytes_size) < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"


# GGML type → (block_size, type_size) for byte calculation
# Covers all known llama.cpp quantization types.
# block_size = number of elements per block
# type_size  = number of bytes per block
GGML_TYPE_SIZES = {
    0:  (1, 4),   # GGML_TYPE_F32
    1:  (1, 2),   # GGML_TYPE_F16
    2:  (32, 20), # GGML_TYPE_Q4_0
    3:  (32, 22), # GGML_TYPE_Q4_1
    6:  (32, 22), # GGML_TYPE_Q5_0
    7:  (32, 24), # GGML_TYPE_Q5_1
    8:  (32, 34), # GGML_TYPE_Q8_0
    9:  (32, 36), # GGML_TYPE_Q8_1
    10: (16, 13), # GGML_TYPE_Q2_K
    11: (32, 22), # GGML_TYPE_Q3_K
    12: (32, 24), # GGML_TYPE_Q4_K
    13: (32, 28), # GGML_TYPE_Q5_K
    14: (32, 36), # GGML_TYPE_Q6_K
    15: (32, 36), # GGML_TYPE_Q8_K
    16: (256, 56),# GGML_TYPE_IQ2_XXS
    17: (256, 76),# GGML_TYPE_IQ2_XS
    18: (256, 56),# GGML_TYPE_IQ3_XXS
    19: (256, 36),# GGML_TYPE_IQ1_S
    20: (32, 20), # GGML_TYPE_IQ4_NL
    21: (256, 68),# GGML_TYPE_IQ3_S
    22: (256, 76),# GGML_TYPE_IQ2_S
    23: (256, 68),# GGML_TYPE_IQ4_XS
    24: (256, 76),# GGML_TYPE_IQ2_M
    25: (1, 1),   # GGML_TYPE_I8
    26: (1, 2),   # GGML_TYPE_I16
    27: (1, 4),   # GGML_TYPE_I32
    28: (1, 8),   # GGML_TYPE_I64
    29: (1, 8),   # GGML_TYPE_F64
    30: (256, 36),# GGML_TYPE_IQ1_M
    31: (1, 2),   # GGML_TYPE_BF16
    32: (256, 96),# GGML_TYPE_Q4_0_4_4
    33: (256, 96),# GGML_TYPE_Q4_0_4_8
    34: (256, 96),# GGML_TYPE_Q4_0_8_8
    35: (256, 26),# GGML_TYPE_TQ1_0
    36: (256, 42),# GGML_TYPE_TQ2_0
}


def _read_gguf_header(data: bytes) -> Optional[Dict[str, int]]:
    """Parse GGUF header fields: version, metadata_kv_count, tensor_count.

    Returns dict or None if not a valid GGUF file.
    GGUF v3 layout (all little-endian):
        [0:4]  magic  b"GGUF"
        [4:8]  version  uint32
        [8:16] metadata_kv_count  uint64
        [16:24] tensor_count  uint64
    """
    if len(data) < 24 or data[0:4] != b"GGUF":
        return None

    version = struct.unpack('<I', data[4:8])[0]
    metadata_kv_count = struct.unpack('<Q', data[8:16])[0]
    tensor_count = struct.unpack('<Q', data[16:24])[0]

    # Sanity checks
    if version not in (2, 3):
        return None
    if metadata_kv_count > 10000 or tensor_count > 100000:
        return None

    return {
        "version": version,
        "metadata_kv_count": metadata_kv_count,
        "tensor_count": tensor_count,
    }


def _gguf_scalar_size(entry_type: int) -> int:
    """Return the byte size of a scalar GGUF v3 value type.

    Type enum (from GGUF spec):
        0:UINT8(1B)  1:INT8(1B)  2:UINT16(2B)  3:INT16(2B)
        4:UINT32(4B)  5:INT32(4B)  6:FLOAT32(4B)  7:BOOL(1B)
        10:UINT64(8B)  11:INT64(8B)  12:FLOAT64(8B)
    """
    if entry_type in (0, 1, 7):
        return 1
    if entry_type in (2, 3):
        return 2
    if entry_type in (4, 5, 6):
        return 4
    if entry_type in (10, 11, 12):
        return 8
    return 0


def _skip_gguf_kv_entry(data: bytes, offset: int) -> int:
    """Skip a single GGUF metadata KV entry and return the next offset.

    GGUF v3 KV entry layout (verified from hex dump):
        key_len   uint32
        padding   4 bytes (to align key to 8-byte boundary from entry start)
        key       char[key_len]
        type      uint32  (right after key, no alignment)
        value     depends on type  (right after type, no alignment)

    Entries are packed immediately — no alignment between entries.
    GGUF type enum: 8=STRING, 9=ARRAY, others are scalars (see _gguf_scalar_size).
    """
    if offset + 8 > len(data):
        return len(data)

    key_len = struct.unpack('<I', data[offset:offset + 4])[0]
    if key_len > 10000:
        return len(data)  # malformed — bail

    # Key starts at offset + 8 (key_len uint32 + 4 bytes padding)
    key_start = offset + 8
    if key_start + key_len > len(data):
        return len(data)

    # Type is right after the key (no alignment)
    type_off = key_start + key_len
    if type_off + 4 > len(data):
        return len(data)
    entry_type = struct.unpack('<I', data[type_off:type_off + 4])[0]

    # Value starts right after type (no alignment)
    val_off = type_off + 4
    if val_off > len(data):
        return len(data)

    if entry_type == 8:  # STRING
        if val_off + 8 > len(data):
            return len(data)
        str_len = struct.unpack('<Q', data[val_off:val_off + 8])[0]
        if str_len > 1000000:
            return len(data)  # sanity check
        return val_off + 8 + str_len
    elif entry_type == 9:  # ARRAY
        if val_off + 12 > len(data):
            return len(data)
        # arr_type is uint32, NOT uint8
        arr_type = struct.unpack('<I', data[val_off:val_off + 4])[0]
        n_items = struct.unpack('<Q', data[val_off + 4:val_off + 12])[0]
        if n_items > 1000000:
            return len(data)  # sanity check
        item_off = val_off + 12
        for _ in range(n_items):
            if arr_type == 8:  # array of strings
                if item_off + 8 > len(data):
                    return len(data)
                il = struct.unpack('<Q', data[item_off:item_off + 8])[0]
                if il > 1000000:
                    return len(data)
                item_off += 8 + il
            else:
                sz = _gguf_scalar_size(arr_type)
                if sz == 0:
                    return len(data)
                item_off += sz
        return item_off
    else:
        # Scalar value
        sz = _gguf_scalar_size(entry_type)
        if sz == 0:
            return len(data)  # unknown scalar type
        return val_off + sz


def _split_gguf_sizes(path: str) -> tuple[Optional[int], Optional[int]]:
    """Sizes for a split GGUF model, in bytes.

    A split model is named ``<base>-<NNNNN>-of-<NNNNN>.gguf``. llama.cpp
    writes all metadata into the metadata shard(s) and distributes the tensor
    data across the remaining shards. Reading only shard 1 gives a tiny
    file_size (metadata) and tensor_bytes=0, so the estimate collapses to ~9 MB
    for a multi-shard model.

    Returns ``(total_on_disk, tensor_bytes)``:
      * total_on_disk = sum of every shard's size (the real model size).
      * tensor_bytes  = sum of the shards that actually contain tensors
        (header tensor_count > 0). For quantized models this IS the GPU weight
        size — quantized weights stay in their packed form on VRAM, so no
        metadata haircut is needed (that haircut is only for single-file models
        where the tokenizer/vocab sits inline).

    Returns ``(None, None)`` when the path is not part of a complete split family.
    """
    p = Path(path)
    m = re.match(r"^(.*?)-(\d{5})-of-(\d{5})\.gguf$", p.name)
    if not m:
        return (None, None)
    base, total = m.group(1), int(m.group(3))
    total_size = 0
    tensor_size = 0
    for i in range(1, total + 1):
        shard = p.with_name(f"{base}-{i:05d}-of-{total:05d}.gguf")
        if not shard.exists():
            return (None, None)  # incomplete split — single-file fallback
        size = shard.stat().st_size
        total_size += size
        # tensor_count sits at a fixed offset in the GGUF header.
        try:
            with open(shard, "rb") as f:
                head = f.read(24)
            tc = struct.unpack("<Q", head[16:24])[0] if len(head) >= 24 else 0
        except OSError:
            tc = 0
        if tc > 0:
            tensor_size += size
    return (total_size, tensor_size)


# VBR lazy-mode floor calibration. Before any tokens are cached, the resident
# non-weight process footprint (compute buffers + any constant linear-attention
# state + CUDA runtime, folded in) scales with the MODEL'S WEIGHT SIZE, not with
# its KV-layer count. Calibrated against three clean zero-request floor launches
# (measure_floor.py → /tmp/floor_results.json, 2026-09-05):
#   Qwen3-1.7B   (866 MiB,  28 KV, dense)    -> 830  MiB
#   Qwen3.6-27B  (13151,   16 KV, hybrid 48 linear-attention layers) -> 3007
#   Nemotron-30B (17964,   52 KV, MoE)       -> 4284
# The old "scale by KV-layer count, anchor Nemotron 52-layer @ 3600" model is
# disproven by the data: a 16-KV-layer model has a LARGER footprint than a
# 28-KV-layer one. The weight-scaled line below is the least-squares fit to
# all three (R^2=0.99, <=7% error per point).
_VBR_IDLE_FLOOR_MB = 605.0        # intercept: baseline non-weight idle footprint
_VBR_IDLE_PER_WEIGHT_MB = 0.197   # non-weight footprint per MiB of GPU-resident weights


def _vbr_lazy_base_mb(model_info: Dict[str, Any]) -> int:
    """Estimated VBR KV-cache floor (MB) when /slots has no usable token count yet.

    VBR allocates lazily and tracks used tokens, so before any tokens are
    cached the resident non-weight footprint is small and roughly proportional
    to the model's weight size (compute buffers + constant linear-attention
    state + CUDA runtime) — not the full ctx_size and not a fixed KV-layer
    constant. This is a pre-request / no-server estimate; once /slots reports
    tokens the live kv_bpv path takes over (see estimate_vram()).

    Calibrated from three clean zero-request floor launches (see the constants
    above). Returns the footprint in MB.
    """
    weights_mb = (model_info.get("tensor_bytes") or model_info.get("file_size") or 0) / (1024 * 1024)
    return int(_VBR_IDLE_FLOOR_MB + _VBR_IDLE_PER_WEIGHT_MB * weights_mb)


def read_gguf_tensor_bytes(path: str) -> Optional[int]:
    """Parse the GGUF tensor table and return the total bytes of all tensors.

    Reads enough of the file to cover the header, metadata, and tensor table.
    Uses GGML block sizes to correctly calculate quantized tensor sizes.

    Returns total bytes or None if parsing fails.
    """
    try:
        file_size = os.path.getsize(path)
    except OSError:
        return None

    # Estimate how much to read: header + metadata + tensor table
    # Metadata can be large (tokenizer/vocab) — large MoE models may have
    # 50+ MB of tokenizer metadata. Tensor table is small (~5 KB).
    # Read up to 100 MB to be safe; for smaller files read everything.
    read_size = min(file_size, 100 * 1024 * 1024)

    try:
        with open(path, "rb") as f:
            data = f.read(read_size)
    except OSError:
        return None

    header = _read_gguf_header(data)
    if header is None:
        return None

    tensor_count = header["tensor_count"]
    if tensor_count == 0:
        return 0

    # Skip metadata KV entries to reach the tensor table.
    # The header's metadata_kv_count can over-count (some files include
    # tokenizer array items in the count). Detect the tensor table by
    # checking that the next entry's key is valid ASCII — tensor table
    # entries start with a uint64 name_len, not a printable key.
    offset = 24  # after header
    for _ in range(header["metadata_kv_count"]):
        # Peek at the next entry's key_len to detect tensor table
        if offset + 12 > len(data):
            return None
        next_key_len = struct.unpack('<I', data[offset:offset + 4])[0]
        # If key_len is zero, we may be at a valid empty-key entry or
        # at the tensor table boundary. Check the key for validity.
        next_key_start = offset + 8
        if next_key_len > 0 and next_key_start + next_key_len > len(data):
            return None
        # Valid metadata keys are printable ASCII — NUL bytes or absurdly
        # large key_len mean we're in tensor table data being misread as a key
        if next_key_len == 0 or next_key_len > 1000:
            # Try to read past this entry; if it fails we're at the tensor table
            test_off = _skip_gguf_kv_entry(data, offset)
            if test_off >= len(data) or test_off <= offset:
                break
            # Entry was valid (empty key is rare but possible), continue
            offset = test_off
            continue
        next_key = data[next_key_start:next_key_start + next_key_len]
        if b'\x00' in next_key:
            break

        offset = _skip_gguf_kv_entry(data, offset)
        if offset >= len(data):
            return None  # truncated data — not enough read

    # After metadata ends, scan forward for the tensor table.
    # The table starts with the embedding token tensor — look for
    # known first-tensor names to avoid false positives in metadata
    # padding or boundary regions.
    first_tensor_names = [
        b"token_embd.weight",   # Standard naming (llama, qwen, etc.)
        b"tok_embd.weight",     # Alternative naming
        b"tok_embeddings.weight",  # GPT-NeoX style
    ]
    tensor_table_offset: int | None = None
    for search_name in first_tensor_names:
        idx = data.find(search_name, offset)
        if idx > 0 and idx >= 8:
            name_len = struct.unpack('<Q', data[idx - 8:idx])[0]
            if name_len == len(search_name):
                tensor_table_offset = idx - 8
                break

    # Fallback: if we didn't find a known first tensor, scan for any
    # valid tensor entry (name_len + printable name with a dot).
    if tensor_table_offset is None:
        scan = offset
        while scan < len(data) - 8:
            name_len = struct.unpack('<Q', data[scan:scan + 8])[0]
            if 1 <= name_len <= 200 and scan + 8 + name_len <= len(data):
                candidate_name = data[scan + 8:scan + 8 + name_len]
                if all(32 <= b < 127 for b in candidate_name) and b'.' in candidate_name:
                    tensor_table_offset = scan
                    break
            scan += 1

    if tensor_table_offset is None:
        return None  # couldn't find tensor table

    offset = tensor_table_offset

    # Now iterate through tensor entries
    total_tensor_bytes = 0
    for _ in range(tensor_count):
        if offset + 12 > len(data):
            break  # truncated

        # name_len (uint64)
        name_len = struct.unpack('<Q', data[offset:offset + 8])[0]
        offset += 8

        if offset + name_len > len(data):
            break  # truncated
        # Skip tensor name
        offset += name_len

        if offset + 12 > len(data):
            break

        # n_dims (uint32)
        n_dims = struct.unpack('<I', data[offset:offset + 4])[0]
        offset += 4

        if offset + (n_dims * 8) + 12 > len(data):
            break

        # dims (n_dims × uint64) — calculate total elements
        total_elements = 1
        for _ in range(n_dims):
            dim = struct.unpack('<Q', data[offset:offset + 8])[0]
            total_elements *= dim
            offset += 8

        # dtype (uint32) — GGML type
        dtype = struct.unpack('<I', data[offset:offset + 4])[0]
        offset += 4

        # tensor offset (uint64) — skip it
        offset += 8

        # Calculate tensor size from dtype + elements
        block_info = GGML_TYPE_SIZES.get(dtype)
        if block_info:
            block_size, type_size = block_info
            # Number of blocks (rounded up)
            num_blocks = (total_elements + block_size - 1) // block_size
            tensor_bytes = num_blocks * type_size
            total_tensor_bytes += tensor_bytes

    return total_tensor_bytes


def read_gguf_tensor_count(path: str) -> int:
    """Read tensor count from GGUF header."""
    try:
        with open(path, "rb") as f:
            data = f.read(24)

        if len(data) < 24 or data[0:4] != b"GGUF":
            return 0

        return struct.unpack('<Q', data[16:24])[0]
    except Exception:
        return 0


# Architekturen die von llama.cpp unterstützt werden (llama.cpp/src/llama-arch.cpp)
# HINWEIS: Neue Architekturen in llama.cpp müssen hier ergänzt werden, sonst
# warnen die statischen Checks (Modell-Auswahl, Preset-Load) falsch positiv.
# Autoritativ bleibt der Binary-Dry-Run im Pre-Start-Check (llauncher.py).
KNOWN_LLAMA_ARCHITECTURES = {
    "llama", "mamba", "gpt-neox", "stablelm", "stablelm2", "phi", "phi-3", "phi3",
    "gpt-2", "bert", "qwen2", "qwen2_moe", "qwen2_vl", "gptj", "starcoder2",
    "command-r", "command-r-plus", "internlm2", "internlm", "minicpm", "minicpm3",
    "chatglm", "dbrx", "deepseek-v2", "deepseek-v3", "xverse", "falcon", "falcon2",
    "smollm", "olmo", "olmo2", "arctic", "gemma", "gemma2", "gemma3", "gemma3n", "gemma4",
    "jamba", "jetmoe", "bloom", "mpt", "persimmon", "exaone3", "granite",
    "granite-dbrx", "grok-1", "grok1", "olmoe", "openelm", "owltow", "platypus2",
    "telechat", "textgen", "whisper", "t5", "bart", "bart2",
    "nemotron", "nemotron_h_moe", "nemotron_hpu_moe", "pwm",
    "ernie", "ernievision", "deepseek-vl", "molmo", "pangu",
    "baichuan", "qwen", "qwen1_5", "qwen35", "qwen35moe", "qwen4exp", "xglm", "refact", "smaug",
    "griffin", "baidu",
    "laguna",
}


# Stabiler Marker fuer den Combo-Eintrag "keine Engine gefunden". Der
# Anzeigetext des Eintrags ist uebersetzt (Locale-Key exe_not_found);
# interne Checks vergleichen itemData gegen diese Konstante, niemals gegen
# den Anzeigetext.
EXE_NOT_FOUND = "__engine_not_found__"


def combo_is_not_found(combo) -> bool:
    """True, wenn der aktuelle Combo-Eintrag der Engine-nicht-gefunden-
    Marker ist (itemData-Vergleich; der Anzeigetext ist uebersetzt)."""
    if combo is None:
        return False
    try:
        return combo.currentData() == EXE_NOT_FOUND
    except Exception:
        return False


# Trennzeichen fuer angereicherte Executable-Anzeigetexte. exe_display_name()
# schneidet davor ab, damit die klare Engine-Name-Logik ("basalt",
# "llama-server") unveraendert bleibt, obwohl die Combo auch Eintraege wie
# "basalt · 0.8.0 · built 2026-12-18 12:00" zeigt.
EXE_INFO_SEP = " · "

# Cache pro Executable-Pfad: --version wird nur einmal pro Binärdatei ausgeführt.
_EXE_VERSION_CACHE: dict = {}


def get_exe_version_info(exe_path) -> dict:
    """Version + Build-Zeit eines Engine-Executables bestimmen.

    Führt `<exe> --version` aus (Timeout 3 s, Ergebnis pro Pfad gecacht) und
    leitet die Build-Zeit aus der Datei-MTime ab — llama.cpp und Basalt
    stellen kein Build-Datum im --version-Output bereit, die MTime der (lokal
    gebauten) Binärdatei ist die praktische Build-Zeit. Jede Seite ist
    optional: bei Fehlern bleibt sie None und die Anzeige schrumpft auf den
    nackten Namen.

    Returns:
        dict: version (str|None), build_time (str|None), detail (str, Rohtext
        für den Combo-Tooltip).
    """
    if not exe_path:
        return {"version": None, "build_time": None, "detail": ""}
    try:
        resolved = Path(exe_path).resolve()
        mtime = resolved.stat().st_mtime
        cache_key = f"{resolved}|{mtime}"
    except OSError:
        cache_key = str(exe_path)
    if cache_key in _EXE_VERSION_CACHE:
        return _EXE_VERSION_CACHE[cache_key]

    version = None
    detail_lines = []
    try:
        proc = subprocess.run(
            [str(exe_path), "--version"],
            capture_output=True, text=True, timeout=3,
        )
        raw = (proc.stdout or "") + (proc.stderr or "")
        detail_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if detail_lines:
            first = re.sub(r"^version\s*:\s*", "", detail_lines[0],
                           flags=re.IGNORECASE).strip()
            tokens = first.split()
            # Redundanten Engine-Namen am Zeilenanfang ueberspringen
            # ("basalt 0.8.0" -> "0.8.0")
            exe_base = Path(str(exe_path)).name.lower()
            if tokens and tokens[0].lower().lstrip("v") == exe_base \
                    and len(tokens) > 1:
                tokens = tokens[1:]
            version = tokens[0] if tokens else None
    except Exception:
        version = None
        detail_lines = []

    build_time = None
    try:
        build_time = datetime.fromtimestamp(
            Path(exe_path).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        build_time = None

    info = {
        "version": version,
        "build_time": build_time,
        "detail": " | ".join(detail_lines),
    }
    _EXE_VERSION_CACHE[cache_key] = info
    return info


def exe_display_name(text) -> str:
    """Klarer Executable-Name aus (ggf. angereichertem) Combo-Item-Text.

    Angereichert ist der Text als '<name> · <version> · built <datum>';
    zurück kommt der Teil vor dem ersten Trennzeichen. Nackte Namen
    ('basalt') bleiben unverändert — so funktioniert die Name-Logik für
    sowohl von add_exe_item() erzeugte als auch direkt per addItem()
    gesetzte Einträge.
    """
    return (text or "").split(EXE_INFO_SEP)[0].strip()


def _default_built_label() -> str:
    """Standard-Label fuer die Build-Zeit: aus der eingestellten Sprache.

    Laedt i18n lazy (gguf_utils bleibt ohne PyQt/i18n importierbar) und faellt
    auf das englische 'built' zurueck, wenn keine Uebersetzung verfuegbar ist.
    So wird die konfigurierte Sprache (de/en/...) auch fuer Aufrufer berueck-
    sichtigt, die kein built_label durchreichen — Englisch ist der Fallback.
    """
    try:
        from core.i18n import I18nManager
        label = I18nManager.get_instance().gettext("exe_built_label")
        # gettext gibt bei fehlender Übersetzung den Key zurück — dann den
        # englischen Fallback 'built' verwenden (Englisch ist die Defaultsprache).
        return label if label and label != "exe_built_label" else "built"
    except Exception:
        return "built"


def format_exe_item(name: str, info: dict, built_label: str | None = None) -> str:
    """Combo-Item-Text aus Name + Versions-Infos (fehlende Teile entfallen).

    built_label: Wort vor der Build-Zeit. None -> per _default_built_label()
    aus der eingestellten Sprache aufloesen (Fallback 'built'). Aufrufer
    koennen einen uebersetzten String durchreichen, um die Aufloesung selbst
    zu steuern (gguf_utils bleibt dadurch i18n-frei importierbar).
    """
    if built_label is None:
        built_label = _default_built_label()
    parts = [name]
    if info.get("version"):
        parts.append(info["version"])
    if info.get("build_time"):
        parts.append(f"{built_label} {info['build_time']}")
    return EXE_INFO_SEP.join(parts)


def add_exe_item(combo, name: str, exe_path=None, data=None,
                 built_label: str | None = None):
    """Engine-Executable als angereicherten Combo-Eintrag hinzufügen.

    Anzeigetext: '<name> · <version> · <built_label> <build_time>' (nur die
    Teile, die beschafft werden konnten). itemData (UserRole) trägt
    exe_path bzw. data für die Binär-Auflösung; der volle --version-Text
    landet als Tooltip. Gibt den Index des neuen Eintrags zurück.
    """
    if exe_path:
        info = get_exe_version_info(exe_path)
        item_data = str(exe_path)
    else:
        info = {"version": None, "build_time": None, "detail": ""}
        item_data = data
    combo.addItem(format_exe_item(name, info, built_label=built_label),
                  item_data)
    idx = combo.count() - 1
    if info.get("detail"):
        try:
            # Qt.ItemDataRole.ToolTipRole == 3 (stabil seit Qt4) — Role-Wert
            # direkt verwenden, damit gguf_utils PyQt-frei bleibt.
            combo.setItemData(idx, info["detail"], 3)
        except Exception:
            pass
    return idx


def find_exe_by_name(combo, name: str) -> int:
    """Index des Combo-Eintrags mit diesem klaren Namen (-1 wenn nicht gefunden).

    Vergleicht über exe_display_name(), damit angereicherte Anzeigetexte noch
    über den kurzen Namen ('basalt') auffindbar sind — ersetzt findText() für
    die exe_combo.
    """
    if combo is None:
        return -1
    try:
        for i in range(combo.count()):
            if exe_display_name(combo.itemText(i)) == name:
                return i
    except Exception:
        return -1
    return -1


def get_binary_path(window) -> str | None:
    """Resolve the configured llama-server binary path from the main window.

    Returns the full path or None if not available.
    """
    try:
        exe_name = exe_display_name(window.exe_combo.currentText())
        if not exe_name or combo_is_not_found(window.exe_combo):
            return None
        cpp_path = window.llama_cpp_path
        # Try exe_line first (set by fork switch or browse)
        if hasattr(window, 'exe_line') and window.exe_line.text():
            candidate = Path(window.exe_line.text())
            if candidate.exists() and candidate.is_file():
                return str(candidate)
            # exe_line may be a directory — append exe_name
            if candidate.is_dir():
                candidate = candidate / exe_name
                if candidate.exists():
                    return str(candidate)
        # Fallback search: build/bin, build/, root
        for sub in ["build/bin", "build", ""]:
            p = Path(cpp_path) / sub / exe_name
            if p.exists():
                return str(p)
        return None
    except Exception:
        return None


def check_model_architecture(arch: str, binary_path: str | None = None, model_path: str | None = None) -> str | None:
    """Prüft ob eine GGUF-Architektur vom llama.cpp-Binary unterstützt wird.

    Wenn sowohl binary_path als auch model_path angegeben sind, wird ein kurzes
    Dry-Run (`llama-server -m <model> -c 1 -n 0 --port 0`) ausgeführt und der
    Output auf "architecture ... is not supported" geprüft. Damit werden auch
    nicht-standard Architekturen (z.B. 'laguna') korrekt erkannt.

    Args:
        arch: Architektur-String aus GGUF-Metadaten (z.B. 'llama', 'gemma2')
        binary_path: Pfad zum llama-server Binary (optional).
        model_path: Pfad zum GGUF-Modell (optional, für echten Dry-Run benötigt).

    Returns:
        Architektur-Name als String wenn nicht unterstützt, None wenn OK.
    """
    if not arch or arch == "unknown":
        return None

    # Echter Dry-Run wenn Binary + Modell verfügbar
    if binary_path and model_path:
        try:
            binary_p = Path(binary_path)
            model_p = Path(model_path)
            if binary_p.exists() and os.access(str(binary_p), os.X_OK) and model_p.exists():
                result = _check_architecture_binary(binary_path, model_path, arch)
                if result is not None:
                    return result  # Definitiv nicht unterstützt
                return None  # Definitiv unterstützt (kein Fehler aufgetreten)
        except Exception:
            pass  # Fallback zur statischen Liste

    # Fallback: statische Whitelist
    if arch in KNOWN_LLAMA_ARCHITECTURES:
        return None

    return arch


def _check_architecture_binary(binary_path: str, model_path: str, arch: str) -> str | None:
    """Dry-Run: Startet llama-server mit minimalem Kontext und prüft auf Arch-Fehler.

    Args:
        binary_path: Pfad zum llama-server Binary
        model_path: Pfad zum GGUF-Modell
        arch: Architektur-Name

    Returns:
        arch (String) wenn "not supported" im Output, None wenn kein Fehler.
    """
    try:
        proc = subprocess.Popen(
            [binary_path, "-m", model_path, "-c", "1", "-n", "0", "--port", "0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            _, stderr_out = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr_out = proc.communicate(timeout=1)

        combined = (stderr_out or "").lower()
        if "not supported" in combined and arch.lower() in combined:
            return arch
        # Auch nach "failed to load model" oder "error" suchen, falls der Build
        # die Fehlermeldung anders formuliert
        if "failed to load model" in combined:
            return arch
        return None

    except (FileNotFoundError, OSError):
        return None


def get_model_info(path: str) -> Dict[str, Any]:
    """Extract model info from GGUF file."""
    try:
        stat = os.stat(path)
    except Exception:
        return {"filename": Path(path).name}
    
    # Read header info
    with open(path, "rb") as f:
        data = f.read(16)
    
    version = 3
    if len(data) >= 8:
        version = struct.unpack('<I', data[4:8])[0]
    
    # Read values using direct search (most reliable)
    name = read_gguf_string_value(path, "general.name")
    arch = read_gguf_string_value(path, "general.architecture") or "unknown"
    ctx_len = read_gguf_context_length(path)
    tensor_count = read_gguf_tensor_count(path)
    
    # Architecture-specific prefix for metadata keys
    # Try both the arch-specific prefix and generic fallbacks
    block_count = (
        read_gguf_integer(path, f"{arch}.block_count", min_val=1, max_val=500) or
        read_gguf_integer(path, "block_count", min_val=1, max_val=500)
    )
    embedding_length = (
        read_gguf_integer(path, f"{arch}.embedding_length", min_val=1, max_val=3000000) or
        read_gguf_integer(path, "embedding_length", min_val=1, max_val=3000000)
    )
    
    # Attention parameters for VRAM calculation
    head_count = (
        read_gguf_integer(path, f"{arch}.attention.head_count", min_val=1, max_val=500) or
        read_gguf_integer(path, "attention.head_count", min_val=1, max_val=500)
    )
    key_head_count = (
        read_gguf_integer(path, f"{arch}.attention.key_head_count", min_val=1, max_val=500) or
        read_gguf_integer(path, "attention.key_head_count", min_val=1, max_val=500) or
        read_gguf_integer(path, f"{arch}.attention.head_count_kv", min_val=1, max_val=500) or
        read_gguf_integer(path, "attention.head_count_kv", min_val=1, max_val=500)
    )
    # For GQA: key_head_count < head_count; for MHA: key_head_count == head_count
    # Fallback: assume MHA (key_head_count == head_count), default to 1 if unknown
    if key_head_count is None:
        key_head_count = head_count if head_count is not None else 1

    # KV head dimension — for most models this equals embedding_length // head_count,
    # but MTP models (Qwen3.6, etc.) store a separate attention.key_length that
    # differs from the Q-head dimension. Prefer the explicit GGUF key_length.
    kv_head_dim = (
        read_gguf_integer(path, f"{arch}.attention.key_length", min_val=1, max_val=4096) or
        read_gguf_integer(path, "attention.key_length", min_val=1, max_val=4096)
    )
    if kv_head_dim is None and embedding_length and head_count:
        kv_head_dim = embedding_length // head_count

    # Hybrid / sliding-attention layer count. Some models (e.g. Qwen "Flash-Next"
    # qwen4exp) interleave full-attention layers with linear/SSM layers that keep
    # only a CONSTANT state, so their KV does not scale with context. Only the
    # full-attention layers contribute token-scaling KV cache.
    #   full_attention_interval = N  ->  1 in every N blocks has full attention.
    # Dense models leave the interval unset -> kv_layer_count == block_count.
    full_attention_interval = (
        read_gguf_integer(path, f"{arch}.full_attention_interval", min_val=1, max_val=4096) or
        read_gguf_integer(path, "full_attention_interval", min_val=1, max_val=4096)
    )
    kv_layer_count = block_count
    if full_attention_interval and full_attention_interval > 1 and block_count:
        kv_layer_count = (block_count + full_attention_interval - 1) // full_attention_interval

    # Feed-forward dimension (for expert/MoE models)
    ff_length = (
        read_gguf_integer(path, f"{arch}.feed_forward_length", min_val=1, max_val=10000000) or
        read_gguf_integer(path, "feed_forward_length", min_val=1, max_val=10000000)
    )
    
    # Parse tensor bytes from GGUF header (accurate, excludes metadata)
    tensor_bytes = read_gguf_tensor_bytes(path)
    file_size = stat.st_size

    # Split GGUF (-NNNNN-of-NNNNN): llama.cpp writes all metadata into the
    # metadata shard(s) and the tensors across the remaining shards. Reading
    # only shard 1 gives a tiny file_size (metadata) and tensor_bytes=0, so the
    # estimate collapses to ~9 MB for a multi-shard model. Use the whole family
    # instead: the real on-disk size for file_size, and the sum of the
    # tensor-bearing shards as tensor_bytes (quantized weights stay packed on
    # VRAM, so no metadata haircut is needed here).
    split_total, split_tensor = _split_gguf_sizes(path)
    if split_total:
        file_size = split_total
        tensor_bytes = split_tensor

    # Sanity check: the parser only handles standard llama/gpt-neox layouts.
    # For non-standard architectures (MTP, MoE, SSM) it may return garbage
    # — e.g. Qwen3.6-27B MTP returns only ~13% of file_size.  If the parser
    # result is less than 70% of file_size, treat it as a failure.
    if tensor_bytes is not None and file_size > 0:
        if tensor_bytes < file_size * 0.7:
            tensor_bytes = None  # treat as parse failure

    # Fallback: when the parser fails, use a fraction of file_size.
    # GGUF metadata (tokenizer/vocab) is not loaded on GPU.  82% works for both
    # MoE and Dense Qwen models — validated against nvidia-smi.
    if tensor_bytes is None:
        tensor_bytes = int(file_size * 0.82)
    
    result = {
        "filename": Path(path).name,
        "arch": arch,
        "name": name,
        "context_length": ctx_len,
        "file_size": file_size,
        "version": version,
        "tensor_count": tensor_count,
        "tensor_bytes": tensor_bytes,
        "block_count": block_count,
        "embedding_length": embedding_length,
        "head_count": head_count,
        "key_head_count": key_head_count,
        "kv_head_dim": kv_head_dim,
        "full_attention_interval": full_attention_interval,
        "kv_layer_count": kv_layer_count,
        "ff_length": ff_length,
    }
    
    # Remove None values for cleaner output
    return {k: v for k, v in result.items() if v is not None}


def read_gpu_vram() -> Optional[Dict[str, int]]:
    """Query nvidia-smi for GPU VRAM info.
    
    Returns dict with total_mb, used_mb, free_mb or None if GPU not available.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return None
        
        values = [v.strip() for v in result.stdout.strip().split(",")]
        total_mb = int(values[0])
        used_mb = int(values[1])
        return {
            "total_mb": total_mb,
            "used_mb": used_mb,
            "free_mb": total_mb - used_mb,
        }
    except Exception:
        return None


# KV cache type sizes in bytes per element
# Standard: exact bytes/value from GGML block layout (block_size=32)
# Turbo:   bytes/value from block_turbo{2,3,4,8}_0 structs (block_size varies)
# TCQ:     bytes/value from block_turbo{1,2,3}_tcq structs (block_size=128)
# Source:  ggml/src/ggml-common.h (buun-llama-cpp master), ggml/src/ggml.c (type_traits)
#
# VBR (Variable Bit Rate) is a dynamic mode that degrades layer-by-layer.
# When VBR is active, estimate_vram() prefers the live /slots kv_bpv when a
# server is reachable; otherwise it uses a floor-tier estimate (0.38 B/v)
# calibrated from full-degradation measurements.
KV_CACHE_TYPE_SIZES = {
    # Full precision
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    # Quantized (block_size=32)
    "q8_0": 1.0625,   # 34 / 32 = 8.5 bits/value
    "q4_0": 0.625,    # 20 / 32 = 5 bits/value
    "q4_1": 0.6875,   # 22 / 32 = 5.5 bits/value
    "iq4_nl": 0.625,  # 20 / 32 = 5 bits/value
    "q5_0": 0.6875,   # 22 / 32 = 5.5 bits/value
    "q5_1": 0.75,     # 24 / 32 = 6 bits/value
    # TurboQuant — PolarQuant (from ggml-common.h block_turbo*_0)
    # turbo2: block_size=32, 10 bytes total
    "turbo2": 0.3125,       # 10 / 32 = 2.5 bits/value
    "turbo2_0": 0.3125,
    # turbo3: block_size=128, 50 bytes total (norm 2 + qs 32 + signs 16)
    "turbo3": 0.390625,     # 50 / 128 = 3.125 bits/value
    "turbo3_0": 0.390625,
    # turbo4: block_size=128, 66 bytes total (norm 2 + qs 64)
    "turbo4": 0.515625,     # 66 / 128 = 4.125 bits/value
    "turbo4_0": 0.515625,
    # turbo8: block_size=128, 130 bytes total (norm 2 + qs 128)
    "turbo8": 1.015625,     # 130 / 128 = 8.125 bits/value
    "turbo8_0": 1.015625,
    # TurboQuant — TCQ (Trellis-Coded Quantization) (from ggml-common.h block_turbo*_tcq)
    # turbo3_tcq: block_size=128, 52 bytes total (norm 2 + qs 49 + pad 1)
    "turbo3_tcq": 0.40625,  # 52 / 128 = 3.25 bits/value
    # turbo2_tcq: block_size=128, 36 bytes total (norm 2 + qs 33 + pad 1)
    "turbo2_tcq": 0.28125,  # 36 / 128 = 2.25 bits/value
    # turbo1_tcq: block_size=128, 20 bytes total (norm 2 + qs 17 + pad 1)
    "turbo1_tcq": 0.15625,  # 20 / 128 = 1.25 bits/value
    # TQ3_0 (unixsysdev/llama-turboquant, block_size=32)
    "tq3_0": 0.4375,  # 14 / 32 = 3.5 bits/value (qs 8 + qr 4 + gamma 2)
    # VBR (Variable Bit Rate) — dynamic, starts at turbo8 tier and degrades.
    # Empirical value: 0.38 B/v (~3.0 bpv), derived from live GPU measurement
    # at 117K tokens where 52/65 layers were degraded (avg 0.36 B/v on degraded).
    # At max context (262K), all layers are degraded — 0.38 is the safe average.
    # The old 0.72 was measured at 120K with only partial degradation.
    "vbr": 0.38,  # ~3.0 bits/value (empirical from live GPU at full degradation)
}


def estimate_vram_from_preset(
    preset: Dict[str, Any],
    calibrated_v_bytes: float | None = None,
    model_path: str | None = None,
) -> Dict[str, Any]:
    """Estimate VRAM from a preset dict (shared by GUI and headless mode).

    This function encapsulates the full estimation pipeline:
    - Loads model info from the preset selected_model path
    - Extracts VRAM-relevant params from preset params
    - Handles nemotron_h_moe special ctx_size override from /slots API
    - Passes calibrated VBR bytes when available

    Returns the same dict as estimate_vram().

    Raises ValueError if preset is missing required keys.
    """
    from pathlib import Path as _Path

    if not preset:
        raise ValueError("preset is required")

    selected = preset.get("selected_model", "") or ""
    if model_path:
        selected = model_path
    if not selected or not _Path(selected).exists():
        raise ValueError(f"Model not found: {selected}")

    info = get_model_info(selected)
    if not info:
        raise ValueError("Could not read model info from GGUF")

    params = preset.get("params", {})

    # ctx_size -- start with preset value
    ctx_size = params.get("-c", 4096)

    # cache_type detection (needed for VBR logic below)
    cache_type_k = params.get("--cache-type-k", "f16")
    cache_type_v = params.get("--cache-type-v", "f16")
    use_vbr = cache_type_k.lower() == "vbr" or cache_type_v.lower() == "vbr"

    # VBR introspection via /slots — keyed off VBR being active (any architecture),
    # not a specific model family. VBR allocates lazily and tracks USED tokens,
    # so the preset max context (-c) is NOT the startup/actual VRAM.
    #
    # PRIMARY signal: the live `kv_bpv` from /slots. It is the effective
    # bits-per-value averaged over all K+V layer tensors and updates as VBR
    # degrades (verified live: 16.0 -> 9.76 -> 6.1 as context grew). Combined
    # with the used-token count it gives cache size directly — no nvidia-smi,
    # no shed_offer back-calculation (those are kept only for cross-checking).
    arch = info.get("arch")
    vbr_lazy = False       # VBR active but /slots has no usable token data yet
    vbr_live_bpv = None    # live effective bits-per-value from /slots

    if use_vbr:
        try:
            import urllib.request as _ur, json as _j
            from ui.ui_helpers import sanitize_host, host_port
            host_val = sanitize_host(params.get("--host", "localhost") or "localhost")
            slots_url = f"http://{host_val}:{host_port(params.get('--host', '') or '')}/slots"
            req = _ur.Request(slots_url, headers={"Accept": "application/json"})
            with _ur.urlopen(req, timeout=2) as _resp:
                slots_data = _j.loads(_resp.read())
            if slots_data:
                # Pick an active slot (any token activity), else fall back to slot 0.
                slot = None
                for s in slots_data:
                    _n_dec = (s.get("next_token") or [{}])[0].get("n_decoded", 0)
                    if (s.get("n_prompt_tokens", 0) > 0
                            or s.get("n_prompt_tokens_processed", 0) > 0
                            or _n_dec > 0):
                        slot = s
                        break
                if slot is None:
                    slot = slots_data[0]
                # Verify it's our model: /slots doesn't report a model name, so
                # cross-check n_ctx against the preset context size. A mismatch
                # means a different server occupies this port — don't trust its
                # token count or bpv, fall back to the lazy (no-token) estimate.
                slot_ctx = slot.get("n_ctx", 0)
                if slot_ctx > 0 and slot_ctx != ctx_size:
                    vbr_lazy = True
                else:
                    prompt = slot.get("n_prompt_tokens", 0)
                    processed = slot.get("n_prompt_tokens_processed", 0)
                    decoded = (slot.get("next_token") or [{}])[0].get("n_decoded", 0)
                    used = max(prompt, processed) + decoded
                    if used > 0:
                        ctx_size = used
                        vbr_live_bpv = slot.get("kv_bpv")
                    else:
                        # Server running but no tokens yet — VBR has allocated
                        # nothing. Using full preset ctx_size massively overestimates.
                        vbr_lazy = True
        except Exception:
            # /slots unavailable — server not started or no request yet.
            if use_vbr:
                vbr_lazy = True
    elif arch == "nemotron_h_moe":
        # Pre-existing override (unchanged): for non-VBR nemotron, reflect the
        # actual running token count instead of the configured max context.
        try:
            import urllib.request as _ur, json as _j
            from ui.ui_helpers import sanitize_host, host_port
            host_val = sanitize_host(params.get("--host", "localhost") or "localhost")
            slots_url = f"http://{host_val}:{host_port(params.get('--host', '') or '')}/slots"
            req = _ur.Request(slots_url, headers={"Accept": "application/json"})
            with _ur.urlopen(req, timeout=2) as _resp:
                slots_data = _j.loads(_resp.read())
            if slots_data:
                slot = slots_data[0]
                slot_ctx = slot.get("n_ctx", 0)
                if slot_ctx > 0 and slot_ctx != ctx_size:
                    ctx_size = slot_ctx
                else:
                    prompt = slot.get("n_prompt_tokens", 0)
                    decoded = (slot.get("next_token") or [{}])[0].get("n_decoded", 0)
                    used = prompt + decoded
                    if used > 0:
                        ctx_size = used
        except Exception:
            pass

    np_slots = params.get("-np", 1)

    # ngl: handle "all" string from presets
    ngl_raw = params.get("-ngl", 0)
    if isinstance(ngl_raw, str) and ngl_raw.lower() == "all":
        ngl: int = -1
    else:
        ngl = int(ngl_raw)

    # mmproj
    mmproj_path = preset.get("mmproj_path", "")
    mmproj_size = 0
    if mmproj_path:
        try:
            mmproj_size = _Path(mmproj_path).stat().st_size
        except Exception:
            pass

    return estimate_vram(
        model_info=info,
        ngl=ngl,
        ctx_size=ctx_size,
        np_slots=np_slots,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        mmproj_size=mmproj_size,
        vbr_calibrated_v_bytes=calibrated_v_bytes,
        vbr_lazy=vbr_lazy,
        vbr_live_bpv=vbr_live_bpv,
    )


def estimate_vram(
    model_info: Dict[str, Any],
    ngl: int = 0,
    ctx_size: int = 4096,
    np_slots: int = 1,
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    mmproj_size: int = 0,
    vbr_calibrated_v_bytes: float | None = None,
    vbr_lazy: bool = False,
    vbr_live_bpv: float | None = None,
) -> Dict[str, Any]:
    """Estimate VRAM usage for a model given the current parameters.

    Three components:
        VRAM_model   = tensor_bytes × GPU fraction × 1.05 (alignment padding)
        VRAM_context = KV cache + RoPE per slot
        VRAM_overhead = 1024 MB fixed buffer (CUDA runtime + driver)

    Args:
        model_info: Output of get_model_info() — needs tensor_bytes, file_size,
                    block_count, embedding_length, head_count, key_head_count.
        ngl: Number of GPU layers (0 = CPU-only, -1 = all layers).
        ctx_size: Context size in tokens.
        np_slots: Number of parallel slots (default 1, -1 treated as 1).
        cache_type_k: KV cache type for keys (e.g. "f16", "q4_0", "vbr").
        cache_type_v: KV cache type for values.
        mmproj_size: Size of mmproj file in bytes (for vision models).
        vbr_calibrated_v_bytes: When VBR is active, use the live-calibrated V-cache
                     bytes/value from /slots API instead of the static type map.
                     Set by VBR-Calibrate button (e.g. 0.72 for ~5.8 bpv).
        vbr_lazy: True when VBR is active but /slots API is unavailable (server
                  not started or no requests yet). VBR allocates lazily — using the
                  full ctx_size would massively overestimate VRAM. In lazy mode,
                  use a fixed VBR base overhead instead of token-based cache size.

    Returns dict with:
        model_vram_mb: Estimated model weight VRAM in MB
        cache_vram_mb: Estimated KV cache VRAM in MB
        mmproj_vram_mb: Estimated mmproj VRAM in MB
        overhead_mb: Fixed CUDA/driver overhead (1024 MB)
        total_vram_mb: Total estimated VRAM in MB
    """
    # Prefer tensor_bytes (from GGUF header) over file_size.
    # tensor_bytes excludes metadata/tokenizer/vocab — only GPU-relevant weights.
    # llama.cpp keeps tokenizer/metadata on CPU — only tensor weights go to VRAM.
    total_tensor_bytes = model_info.get("tensor_bytes") or model_info.get("file_size", 0)
    block_count = model_info.get("block_count")
    embedding_length = model_info.get("embedding_length")
    head_count = model_info.get("head_count")
    key_head_count = model_info.get("key_head_count") or head_count or 1

    if np_slots < 0 or np_slots == 0:
        np_slots = 1

    # ── Model weights VRAM ──────────────────────────────────────────
    # GGUF layout: tok_embd + N blocks + output projection
    # Each block ≈ total_tensor_bytes / (block_count + 2)
    # Embedding + output always go to GPU when ngl > 0.

    if ngl == 0:
        # CPU-only mode — no weights on GPU
        model_vram_bytes = 0
    elif ngl < 0:
        # -ngl all — full model on GPU
        model_vram_bytes = total_tensor_bytes
    elif block_count and block_count > 0:
        bytes_per_unit = total_tensor_bytes / (block_count + 2)
        gpu_units = min(ngl, block_count) + 2  # ngl blocks + embedding + output
        model_vram_bytes = bytes_per_unit * gpu_units
    else:
        # Fallback: no block info, assume full model
        model_vram_bytes = total_tensor_bytes if total_tensor_bytes > 0 else 0

    # For MoE models the alignment overhead is much smaller (more compact
    # tensor packing, fewer small tensors).
    is_moe = model_info.get("arch") == "nemotron_h_moe"
    if model_vram_bytes > 0:
        model_vram_bytes *= 1.02 if is_moe else 1.05

    # ── KV Cache VRAM ───────────────────────────────────────────────
    # Per llama.cpp llama-kv-cache, per full-attention layer:
    #   K tensor: ctx × key_heads × head_dim values
    #   V tensor: ctx × key_heads × head_dim values (transposed, same count)
    # Total: kv_layers × (K + V) × n_slots, where kv_layers is the number of
    # layers whose KV actually scales with context (see below).
    use_vbr = cache_type_k.lower() == "vbr" or cache_type_v.lower() == "vbr"

    # Number of layers with token-scaling KV cache. Hybrid / sliding-attention
    # models (e.g. Qwen "Flash-Next" qwen4exp, full_attention_interval=4) keep
    # only a CONSTANT state on most layers, so their KV does not grow with
    # context — counting them with block_count overestimates the cache 4x.
    # Dense models have kv_layer_count == block_count (or the field is absent).
    kv_layers = model_info.get("kv_layer_count") or model_info.get("block_count") or 1

    # VBR lazy-mode floor: non-weight idle footprint resident before any
    # tokens are cached. Scales with the model's weight size (see
    # _vbr_lazy_base_mb), not a fixed KV-layer constant.
    vbr_lazy_base_mb = _vbr_lazy_base_mb(model_info)

    if use_vbr and vbr_live_bpv is not None:
        # PRIMARY live path. The running server reports the effective
        # bits-per-value averaged over ALL K+V layer tensors (kv_bpv) and the
        # used-token count has already been substituted into ctx_size by
        # estimate_vram_from_preset(). VBR allocates lazily and tracks used
        # tokens, so this is the actual current cache size — no static type
        # map, no nvidia-smi / shed_offer back-calculation (those remain a
        # cross-check only). Verified live on qwen4exp: this reproduces the
        # measured per-token F16 slope to <1%.
        if ctx_size > 0 and key_head_count:
            head_dim = model_info.get("kv_head_dim") or (
                (embedding_length // head_count) if embedding_length and head_count else 1
            )
            per_tensor_bytes = ctx_size * key_head_count * head_dim * (max(vbr_live_bpv, 0.0) / 8.0)
            total_cache_bytes = int(2 * per_tensor_bytes * np_slots * kv_layers)
            # Sanity guard: some server builds report the cache ENTRY type
            # (always F16=16.0) instead of the live effective bpv, so kv_bpv
            # stays at 16.0 even after heavy degradation. A near-F16 reading
            # whose implied cache would FAR exceed the GPU's free memory
            # cannot be real — fall back to the lazy base instead of
            # overestimating. A genuinely-F16 cache sits at ~100-110% of free
            # (it fits by definition); a stale 16.0 on an already-degraded
            # cache was measured at ~220%. 1.5x separates the two.
            if vbr_live_bpv >= 15.0:
                gpu = read_gpu_vram()
                if gpu:
                    free_bytes = gpu["free_mb"] * 1024 * 1024
                    if total_cache_bytes > free_bytes * 1.5:
                        total_cache_bytes = int(vbr_lazy_base_mb * 1024 * 1024)
        else:
            total_cache_bytes = int(vbr_lazy_base_mb * 1024 * 1024)
    elif vbr_lazy and use_vbr:
        # Server not started or no requests yet — VBR allocates lazily.
        # Use the scaled floor instead of the token-based formula.
        total_cache_bytes = int(vbr_lazy_base_mb * 1024 * 1024)
    elif embedding_length and head_count:
        # Static (non-VBR-live) path: derive bytes/value from the configured
        # cache type, or from calibration when VBR is active without a live
        # server. Used for startup estimates before any /slots data exists.
        head_dim = model_info.get("kv_head_dim") or (embedding_length // head_count)

        cache_bytes_k = KV_CACHE_TYPE_SIZES.get(cache_type_k, 2)  # default f16
        cache_bytes_v = KV_CACHE_TYPE_SIZES.get(cache_type_v, 2)

        # Use calibrated bytes/value when VBR is active on either side and the
        # calibrated value shows real degradation (below the static type map).
        # At low token counts VBR stays at F16 (2.0 B/v) — using that for
        # estimation would massively overestimate VRAM.
        if cache_type_v.lower() == "vbr" and vbr_calibrated_v_bytes is not None:
            if vbr_calibrated_v_bytes < cache_bytes_v:
                cache_bytes_v = vbr_calibrated_v_bytes
            # else: calibrated shows F16 at current context → use type map
            #       (VBR will degrade at target context size)

        # Also apply calibration to K-cache when K-side is VBR — the degraded
        # layers have the same B/v for both K and V tensors. Without this, a
        # vbr/vbr config uses the calibrated value for V but the static 0.38
        # fallback for K, roughly doubling the cache estimate.
        if cache_type_k.lower() == "vbr" and vbr_calibrated_v_bytes is not None:
            if vbr_calibrated_v_bytes < cache_bytes_k:
                cache_bytes_k = vbr_calibrated_v_bytes

        # K and V each store: key_heads × head_dim × ctx elements.
        # V is transposed (ne[1]=1) for access but still holds the same
        # number of elements as K — transposition is a layout choice,
        # not a reduction in storage.
        kv_k_per_slot = ctx_size * key_head_count * head_dim * cache_bytes_k
        kv_v_per_slot = ctx_size * key_head_count * head_dim * cache_bytes_v
        kv_per_slot = kv_k_per_slot + kv_v_per_slot

        # Multiply by the token-scaling layer count and slots.
        # RoPE embeddings are computed on-the-fly in llama.cpp, NOT stored.
        total_cache_bytes = kv_per_slot * np_slots * kv_layers
    else:
        # Fallback: rough f16 estimate
        total_cache_bytes = (
            ctx_size * (embedding_length or 4096) * 4 * np_slots
        )

    # ── mmproj VRAM ─────────────────────────────────────────────────
    # llama.cpp loads mmproj as float32 (quantized file → f32 expansion)
    mmproj_mb = (mmproj_size * 2 / (1024 * 1024)) if mmproj_size > 0 else 0

    # ── Fixed overhead ──────────────────────────────────────────────
    overhead_mb = 1024  # CUDA runtime + driver + desktop compositor

    model_vram_mb = model_vram_bytes / (1024 * 1024)
    cache_vram_mb = total_cache_bytes / (1024 * 1024)

    total_vram_mb = model_vram_mb + cache_vram_mb + mmproj_mb + overhead_mb

    return {
        "model_vram_mb": round(model_vram_mb, 1),
        "cache_vram_mb": round(cache_vram_mb, 1),
        "mmproj_vram_mb": round(mmproj_mb, 1),
        "overhead_mb": overhead_mb,
        "total_vram_mb": round(total_vram_mb, 1),
    }


def suggest_ngl(
    model_info: Dict[str, Any],
    ctx_size: int = 4096,
    np_slots: int = 1,
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    mmproj_size: int = 0,
    free_vram_mb: int = 0,
) -> int:
    """Calculate the maximum safe -ngl value given available VRAM.

    Uses binary-free math:
        available = free_vram_mb - cache_mb - overhead_mb - mmproj_mb
        bytes_per_layer = total_tensor_bytes / (block_count + 2)
        ngl = available / bytes_per_layer × 0.95 (safety margin)

    Returns:
        -1 if the full model fits
        n  if partial offload is optimal (1..block_count)
        0  if even 1 layer + context exceeds free VRAM
    """
    block_count = model_info.get("block_count")
    if not block_count or block_count <= 0:
        return -1  # can't determine, assume all

    total_tensor_bytes = model_info.get("tensor_bytes") or model_info.get("file_size", 0)
    if not total_tensor_bytes:
        return -1

    # Estimate cache + overhead + mmproj (these are ngl-independent)
    cache_vram = estimate_vram(
        model_info=model_info,
        ngl=0,  # model weights stay on CPU
        ctx_size=ctx_size,
        np_slots=np_slots,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        mmproj_size=mmproj_size,
    )
    non_model_mb = (
        cache_vram["cache_vram_mb"]
        + cache_vram["overhead_mb"]
        + cache_vram["mmproj_vram_mb"]
    )

    # Bytes per layer (each block ≈ tensor_bytes / (block_count + 2))
    bytes_per_unit = total_tensor_bytes / (block_count + 2)
    bytes_per_layer_mb = bytes_per_unit / (1024 * 1024)

    # Available for model weights (with 5% alignment padding)
    available_for_model = free_vram_mb - non_model_mb
    if available_for_model <= 0:
        return 0  # not even cache + overhead fits

    # Full model check: embedding + output + all blocks
    full_model_mb = (bytes_per_unit * (block_count + 2) * 1.05) / (1024 * 1024)
    if full_model_mb <= available_for_model:
        return -1  # full model fits — use -ngl all

    # Calculate max layers that fit
    # embedding + output always go to GPU, so subtract them first
    embd_output_mb = (bytes_per_unit * 2 * 1.05) / (1024 * 1024)
    remaining_mb = available_for_model - embd_output_mb

    if remaining_mb <= 0:
        return 0  # not enough for even embedding + output + 1 layer

    max_layers = int(remaining_mb / bytes_per_layer_mb)
    max_layers = max(0, min(max_layers, block_count))

    return max_layers

def get_vbr_degradation_info(
    gpu_used_mb: int,
    shed_offer: int,
    used_tokens: int,
    model_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Calculate live VBR degradation status from GPU usage and shed_offer.

    Uses nvidia-smi GPU usage + shed_offer from /slots API to back-calculate
    the effective B/v of degraded layers and determine the closest tier.

    Args:
        gpu_used_mb: GPU memory used in MB (from nvidia-smi)
        shed_offer: Bytes freed if all F16 layers degrade to turbo8 (from /slots)
        used_tokens: Current token count in the slot
        model_info: Output of get_model_info()

    Returns dict with:
        bv_avg: Average B/v across all layers
        bv_degraded: B/v of degraded layers only (0 if none degraded)
        layers_f16: Number of layers still at F16
        layers_degraded: Number of degraded layers
        total_layers: Total block count
        closest_tier: Name of closest VBR tier (e.g. 't3')
        closest_bv: B/v of closest tier
    """
    block_count = model_info.get("block_count")
    key_head_count = model_info.get("key_head_count")
    kv_head_dim = model_info.get("kv_head_dim")
    tensor_bytes = model_info.get("tensor_bytes", 0)

    # Default result if we can't calculate
    result = {
        "bv_avg": 0.0,
        "bv_degraded": 0.0,
        "layers_f16": 0,
        "layers_degraded": 0,
        "total_layers": block_count or 0,
        "closest_tier": "",
        "closest_bv": 0.0,
    }

    # Need all inputs to be valid — fail loud (empty result) when the model
    # geometry is missing instead of guessing with 65/4/256 defaults.
    if (gpu_used_mb <= 0 or used_tokens <= 0 or tensor_bytes <= 0
            or not block_count or not key_head_count or not kv_head_dim):
        return result

    # Back-calculate cache size from GPU usage
    # Use 1.02 for MoE (more compact tensor packing), 1.05 for others
    is_moe = model_info.get("arch") == "nemotron_h_moe"
    model_mb = tensor_bytes * (1.02 if is_moe else 1.05) / (1024 * 1024)
    overhead_mb = 1024
    cache_mb = gpu_used_mb - model_mb - overhead_mb
    if cache_mb <= 0:
        return result

    # Average B/v across all layers
    cache_bytes = cache_mb * 1024 * 1024
    bv_avg = cache_bytes / (used_tokens * key_head_count * kv_head_dim * 2 * block_count)
    result["bv_avg"] = bv_avg

    if shed_offer <= 0:
        return result

    # Calculate F16 layers from shed_offer
    shed_per_val = 2.0 - 1.015625  # bytes freed per value when F16 -> turbo8
    layers_f16 = shed_offer / (shed_per_val * used_tokens * key_head_count * kv_head_dim * 2)
    layers_degraded = block_count - layers_f16

    result["layers_f16"] = layers_f16
    result["layers_degraded"] = layers_degraded

    if layers_degraded <= 0:
        return result

    # B/v of degraded layers only
    bv_degraded = (bv_avg * block_count - layers_f16 * 2.0) / layers_degraded
    result["bv_degraded"] = bv_degraded

    # Determine closest tier
    tiers = [
        ("t8", 1.015625),
        ("t4", 0.515625),
        ("t3", 0.40625),
        ("t2", 0.28125),
        ("t1", 0.15625),
    ]
    if bv_degraded > 0:
        closest = min(tiers, key=lambda x: abs(x[1] - bv_degraded))
        result["closest_tier"] = closest[0]
        result["closest_bv"] = closest[1]

    return result
