"""Lecture et écriture de fichiers PLY (nuages de points) avec NumPy seul.

Formats pris en charge : ``ascii``, ``binary_little_endian`` et
``binary_big_endian``. Seul l'élément ``vertex`` est lu ; les éléments
suivants (faces...) sont ignorés.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

_PLY_TYPES = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}  # fmt: skip
_NUMPY_TO_PLY = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort",
                 "i4": "int", "u4": "uint", "f4": "float", "f8": "double"}  # fmt: skip


def _parse_header(handle) -> tuple[str, int, list[tuple[str, str]], int]:
    if handle.readline().strip() != b"ply":
        raise ValueError("fichier PLY invalide : en-tête 'ply' absent")
    fmt, n_vertex, props, header_len = None, None, [], 0
    current = None
    while True:
        line = handle.readline()
        if not line:
            raise ValueError("fichier PLY invalide : 'end_header' absent")
        words = line.decode("ascii", errors="replace").split()
        if not words or words[0] in ("comment", "obj_info"):
            continue
        if words[0] == "end_header":
            header_len = handle.tell()
            break
        if words[0] == "format":
            fmt = words[1]
        elif words[0] == "element":
            current = words[1]
            if current == "vertex":
                n_vertex = int(words[2])
        elif words[0] == "property" and current == "vertex":
            if words[1] == "list":
                raise ValueError("propriété de type liste non gérée dans l'élément vertex")
            props.append((words[2], _PLY_TYPES[words[1]]))
    if fmt is None or n_vertex is None:
        raise ValueError("fichier PLY invalide : format ou élément vertex absent")
    return fmt, n_vertex, props, header_len


def read_ply(path: str | Path) -> dict[str, np.ndarray]:
    """Retourne les propriétés de l'élément ``vertex`` : ``{"x": ..., "y": ..., ...}``."""
    with open(path, "rb") as handle:
        fmt, n_vertex, props, header_len = _parse_header(handle)
        if fmt == "ascii":
            dtype = np.dtype([(name, t) for name, t in props])
            data = np.loadtxt(handle, dtype=dtype, max_rows=n_vertex, ndmin=1)
        elif fmt in ("binary_little_endian", "binary_big_endian"):
            order = "<" if fmt == "binary_little_endian" else ">"
            dtype = np.dtype([(name, order + t) for name, t in props])
            handle.seek(header_len)
            data = np.fromfile(handle, dtype=dtype, count=n_vertex)
        else:
            raise ValueError(f"format PLY inconnu : {fmt}")
    if len(data) != n_vertex:
        raise ValueError(f"fichier PLY tronqué : {len(data)} sommets lus sur {n_vertex}")
    return {name: np.asarray(data[name]) for name in data.dtype.names}


def read_points(path: str | Path) -> np.ndarray:
    """Coordonnées ``(N, 3)`` en ``float64``."""
    vertex = read_ply(path)
    return np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)


def write_ply(
    path: str | Path,
    points: np.ndarray,
    colors: np.ndarray | None = None,
    extra: Mapping[str, np.ndarray] | None = None,
) -> None:
    """Écrit un PLY binaire (little endian).

    ``colors`` : ``(N, 3)`` en ``uint8`` (0-255) ou en flottants dans [0, 1].
    ``extra`` : propriétés scalaires supplémentaires, par ex. ``{"label": labels}``.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points doit être de forme (N, 3), reçu {points.shape}")
    columns: list[tuple[str, np.ndarray]] = [
        ("x", points[:, 0].astype("<f4")),
        ("y", points[:, 1].astype("<f4")),
        ("z", points[:, 2].astype("<f4")),
    ]
    if colors is not None:
        colors = np.asarray(colors)
        if colors.dtype.kind == "f":
            colors = np.clip(np.rint(colors * 255), 0, 255)
        colors = colors.astype("u1")
        columns += [("red", colors[:, 0]), ("green", colors[:, 1]), ("blue", colors[:, 2])]
    for name, values in (extra or {}).items():
        values = np.asarray(values)
        if values.dtype.kind in "iu":
            values = values.astype("<i4")
        elif values.dtype.kind == "f":
            values = values.astype("<f4")
        columns.append((name, values))
    for name, values in columns:
        if len(values) != len(points):
            raise ValueError(f"propriété '{name}' : {len(values)} valeurs pour {len(points)} points")

    dtype = np.dtype([(name, values.dtype.str) for name, values in columns])
    table = np.empty(len(points), dtype=dtype)
    for name, values in columns:
        table[name] = values
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    header += [f"property {_NUMPY_TO_PLY[values.dtype.str[1:]]} {name}" for name, values in columns]
    header.append("end_header")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        table.tofile(handle)
