"""Independent lossless CXYZ cache; never modifies original cohort/cache files."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zlib

import numpy as np


FORMAT = "hsl-lossless-zslabs-v1"


def _capacity(path, incoming, reserve):
    if shutil.disk_usage(path).free - incoming < reserve:
        raise OSError("cache write would violate free-space reserve")


def write_case(path, image, label, affine, provenance, slab_depth=8,
               reserve_bytes=20 * 1024**3):
    """Publish one case atomically; refuse replacing any existing destination."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    image, label, affine = np.asarray(image), np.asarray(label), np.asarray(affine)
    if image.ndim != 4 or image.shape != label.shape or any(v < 1 for v in image.shape):
        raise ValueError("image and label must have matching nonempty CXYZ shapes")
    if image.dtype != np.float16 or label.dtype != np.uint8:
        raise ValueError("expected FP16 image and uint8 label without implicit conversion")
    if not np.isfinite(image).all() or not np.isin(label, [0, 1]).all():
        raise ValueError("image must be finite and label binary")
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or abs(np.linalg.det(affine[:3, :3])) < 1e-12
            or not np.allclose(affine[3], [0, 0, 0, 1])):
        raise ValueError("invalid spatial affine")
    if type(slab_depth) is not int or slab_depth < 1 or type(reserve_bytes) is not int or reserve_bytes < 0:
        raise ValueError("invalid slab depth or space reserve")
    metadata = {"format": FORMAT, "shape": list(image.shape), "affine": affine.tolist(),
                "provenance": provenance, "slab_depth": slab_depth,
                "dtypes": {"image": image.dtype.str, "label": label.dtype.str},
                "chunks": {"image": [], "label": []}}
    json.dumps(metadata, allow_nan=False)  # reject unserializable provenance before writing
    path.parent.mkdir(parents=True, exist_ok=True)
    _capacity(path.parent, 4096, reserve_bytes)
    temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}.partial-", dir=path.parent))
    try:
        for kind, array in [("image", image), ("label", label)]:
            for start in range(0, image.shape[-1], slab_depth):
                stop = min(start + slab_depth, image.shape[-1])
                raw = array[..., start:stop].tobytes(order="C")
                encoded = zlib.compress(raw, level=1)
                _capacity(temporary, len(encoded) + 4096, reserve_bytes)
                name = f"{kind}-{start:06d}.zlib"
                with (temporary / name).open("xb") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
                metadata["chunks"][kind].append({"start": start, "stop": stop,
                    "file": name, "raw_bytes": len(raw), "encoded_bytes": len(encoded),
                    "sha256": hashlib.sha256(encoded).hexdigest()})
        payload = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode()
        _capacity(temporary, len(payload) + 4096, reserve_bytes)
        with (temporary / "metadata.json").open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(path)
        os.rename(temporary, path)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return metadata


class SlabCase:
    """Read only requested Z slabs; checksums are checked on every chunk read."""

    def __init__(self, path):
        self.path = Path(path)
        self.metadata = json.loads((self.path / "metadata.json").read_text())
        m = self.metadata
        if m.get("format") != FORMAT:
            raise ValueError("unsupported slab cache format")
        shape = m["shape"]
        if len(shape) != 4 or any(type(v) is not int or v < 1 for v in shape):
            raise ValueError("invalid tensor shape")
        for kind, dtype in [("image", np.float16), ("label", np.uint8)]:
            if np.dtype(m["dtypes"][kind]) != np.dtype(dtype):
                raise ValueError("invalid tensor dtype")
            position = 0
            for chunk in m["chunks"][kind]:
                if (chunk["start"] != position or not position < chunk["stop"] <= shape[-1]
                        or Path(chunk["file"]).name != chunk["file"]):
                    raise ValueError("invalid slab index")
                position = chunk["stop"]
            if position != shape[-1]:
                raise ValueError("incomplete slab index")

    def read(self, kind, z_start=0, z_stop=None):
        if kind not in ("image", "label"):
            raise ValueError("kind must be image or label")
        shape = self.metadata["shape"]
        if z_stop is None:
            z_stop = shape[-1]
        if (type(z_start) is not int or type(z_stop) is not int
                or not 0 <= z_start < z_stop <= shape[-1]):
            raise ValueError("invalid half-open Z range")
        dtype = np.dtype(self.metadata["dtypes"][kind])
        pieces = []
        for chunk in self.metadata["chunks"][kind]:
            begin, end = chunk["start"], chunk["stop"]
            if end <= z_start or begin >= z_stop:
                continue
            encoded = (self.path / chunk["file"]).read_bytes()
            if (len(encoded) != chunk["encoded_bytes"]
                    or hashlib.sha256(encoded).hexdigest() != chunk["sha256"]):
                raise ValueError("slab checksum mismatch")
            chunk_shape = (*shape[:-1], end - begin)
            expected = int(np.prod(chunk_shape)) * dtype.itemsize
            if expected != chunk["raw_bytes"]:
                raise ValueError("invalid decoded byte length metadata")
            decoder = zlib.decompressobj()
            raw = decoder.decompress(encoded, expected + 1)
            if len(raw) != expected or not decoder.eof or decoder.unused_data:
                raise ValueError("decoded slab length mismatch")
            array = np.frombuffer(raw, dtype=dtype).reshape(chunk_shape)
            pieces.append(array[..., max(z_start - begin, 0):min(z_stop, end) - begin])
        return np.concatenate(pieces, axis=-1)
