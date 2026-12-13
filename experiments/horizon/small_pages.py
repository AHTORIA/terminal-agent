"""Read only permitted values of the six fixed HorizonBench Snappy pages.

The Python side validates the physical shape, nested Thrift compact page headers,
definition levels and dictionary indices. Only the small ID streams use the
general Arrow decoder. No third-party binary is downloaded or checked in.
"""
from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from source import HERE, require

def byte(stream):
    x = stream.read(1)
    require(len(x) == 1, "Unexpected page header end")
    return x[0]


def unsigned(stream):
    value = 0
    for shift in range(0,64,7):
        octet = byte(stream)
        value |= (octet & 127) << shift
        if octet < 128:
            return value
    raise ValueError("Oversized varint")


def signed(stream):
    k = unsigned(stream)
    return (k >> 1) ^ -(k & 1)


def header(stream, depth=0):
    require(depth <= 5, "Unexpected Thrift nesting")
    fields = {}
    field = 0
    while True:
        pair = byte(stream)
        if pair == 0:
            return fields
        step, tag = pair >> 4, pair & 15
        field = field + step if step else signed(stream)
        if tag in (1,2):
            result = tag == 1
        elif tag in (4,5,6):
            result = signed(stream)
        elif tag == 8:
            stream.seek(unsigned(stream), 1)
            result = None
        elif tag == 12:
            result = header(stream, depth+1)
        else:
            raise ValueError(f"Unsupported header tag {tag}")
        fields[field] = result


def dictionary_order(raw, n):
    """A single defined run followed by RLE/hybrid bit-packed IDs."""
    s = BytesIO(raw)
    prefix = int.from_bytes(s.read(4), "little")
    require(prefix == 3 and unsigned(s) == 2*n and byte(s) == 1, "Null or missing values")
    bits = byte(s)
    require(1 <= bits <= 10, "Unexpected bit width")
    values = []
    while len(values) < n:
        command = unsigned(s)
        groups = command >> 1
        require(0 < groups <= 1000, "Bad RLE group count")
        if command & 1:
            for _ in range(groups):
                data = s.read(bits)
                require(len(data) == bits, "Truncated packed IDs")
                word = int.from_bytes(data, "little")
                values.extend((word >> (bits*i)) & ((1 << bits)-1) for i in range(8))
        else:
            v = int.from_bytes(s.read((bits+7)//8), "little")
            values.extend([v]*groups)
    require(len(values) <= n+7 and not s.read() and values[:n] == list(range(n)),
            "Only identity dictionary order is verified")
    return values[:n]


def spans(path, pf):
    import pyarrow as pa
    col = pf.metadata.row_group(0).column(3)
    require(pf.num_row_groups == 1 and col.path_in_schema == "conversation"
            and col.compression == "SNAPPY", "Not a pinned conversation page")
    limit = col.dictionary_page_offset + col.total_compressed_size
    with path.open("rb") as f:
        f.seek(col.dictionary_page_offset)
        h = header(f)
        n = h[7][1]
        require(h[1] == 2 and h[7][2] == 0 and n in (282, 707, 708), "Unknown dictionary page")
        parts = [(f.tell(), h[3], h[2], n, 0)]
        f.seek(h[3], 1)
        require(f.tell() == col.data_page_offset, "Wrong page boundary")
        ids = header(f)
        require(ids[1] == 0 and ids[5][1] == n and ids[5][2] == 8 and 0 < ids[3] <= 2048,
                "Unknown ID encoding")
        raw = pa.Codec("snappy").decompress(f.read(ids[3]), ids[2]).to_pybytes()
        dictionary_order(raw, n)
        if f.tell() < limit:
            data = header(f)
            require(data[1] == 0 and data[5][1] == 425 and data[5][2] == 0, "Unexpected plain pages")
            parts.append((f.tell(), data[3], data[2], 425, 7))
            f.seek(data[3], 1)
        require(f.tell() == limit and sum(p[3] for p in parts) == pf.metadata.num_rows, "Page span mismatch")
    return parts


def compile_reader(directory):
    cc = shutil.which("gcc") or shutil.which("clang")
    require(cc is not None, "Install GCC or Clang, or use the Arrow path with sufficient free RAM")
    exe = Path(directory) / ("snappy_check.exe" if os.name == "nt" else "snappy_check")
    subprocess.run([cc, "-std=gnu11", "-O3", "-Wall", "-Wextra", "-Werror", str(HERE / "stream_snappy.c"),
                    "-o", str(exe)], check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return exe


def extract(exe, stream, packed, unpacked, skip, allowed):
    args = [str(exe), str(packed), str(unpacked), str(skip), "".join("1" if o else "0" for o in allowed)]
    with subprocess.Popen(args, stdin=stream, stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as p:
        for ix, use in enumerate(allowed):
            if not use:
                continue
            length = int.from_bytes(p.stdout.read(4), "little")
            require(0 < length <= 8 * 1024 * 1024, "Missing or oversized selected record")
            data = p.stdout.read(length)
            require(length == len(data), "Partial selected record")
            yield ix, data
        require(not p.stdout.read(1) and p.wait() == 0, "Corrupt page or extra output")


def stream_rows(path, pf, accepted, folder):
    with TemporaryDirectory(dir=folder) as temp:
        exe = compile_reader(temp)
        first = 0
        for start, packed, unpacked, n, skip in spans(path, pf):
            mask = [i + first in accepted for i in range(n)]
            with path.open("rb", buffering=0) as stream:
                stream.seek(start)
                for i, data in extract(exe, stream, packed, unpacked, skip, mask):
                    yield first+i, data
            first += n
