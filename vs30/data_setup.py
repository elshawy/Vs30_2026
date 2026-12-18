"""
Large data files are stored in git as split xz archives (each part under
GitHub's 100 MB limit) in vs30/data/archive/, and are restored to their
original locations in vs30/data/ the first time they are needed.

Restore (normally automatic on import of model_geology / model_terrain):
    python -m vs30.data_setup

Re-pack after changing a large data file (maintainers only):
    python -m vs30.data_setup pack
"""

import hashlib
import json
import lzma
import os
import sys
import tempfile

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ARCHIVE_DIR = os.path.join(DATA_DIR, "archive")
MANIFEST = os.path.join(ARCHIVE_DIR, "manifest.json")

# files (relative to DATA_DIR) too large for git, stored split + compressed
LARGE_FILES = [
    "IWAHASHIYAMAZAKI22.tif",
    "slope.tif",
    os.path.join("QMAP", "NZL_GNS_Classified_Polygons_V4.shp"),
]
PART_SIZE = 90 * 1024 * 1024
CHUNK = 16 * 1024 * 1024


class _PartsReader:
    """Read a sequence of part files as one continuous stream."""

    def __init__(self, paths):
        self._paths = list(paths)
        self._fh = None

    def read(self, size=-1):
        out = b""
        while size < 0 or len(out) < size:
            if self._fh is None:
                if not self._paths:
                    break
                self._fh = open(self._paths.pop(0), "rb")
            data = self._fh.read(-1 if size < 0 else size - len(out))
            if not data:
                self._fh.close()
                self._fh = None
                continue
            out += data
        return out

    def close(self):
        if self._fh is not None:
            self._fh.close()


def _load_manifest():
    with open(MANIFEST) as f:
        return json.load(f)


def _restore(rel, entry):
    target = os.path.join(DATA_DIR, rel)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    parts = [os.path.join(ARCHIVE_DIR, p) for p in entry["parts"]]
    missing = [p for p in parts if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"Missing archive parts for {rel}: {missing}")

    print(f"vs30: extracting {rel} ...", file=sys.stderr, flush=True)
    sha = hashlib.sha256()
    # write to a temp file in the same folder, then rename: never leaves a
    # half-written target behind and is safe if two processes race
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(target), suffix=".part")
    reader = _PartsReader(parts)
    try:
        with os.fdopen(fd, "wb") as out, lzma.open(reader, "rb") as xz:
            while True:
                block = xz.read(CHUNK)
                if not block:
                    break
                sha.update(block)
                out.write(block)
        if sha.hexdigest() != entry["sha256"]:
            raise IOError(f"Checksum mismatch after extracting {rel}")
        os.replace(tmp, target)
    finally:
        reader.close()
        if os.path.exists(tmp):
            os.remove(tmp)


def ensure_data():
    """Extract any large data file that is missing or incomplete."""
    if not os.path.isfile(MANIFEST):
        return
    for rel, entry in _load_manifest().items():
        target = os.path.join(DATA_DIR, rel)
        if os.path.isfile(target) and os.path.getsize(target) == entry["size"]:
            continue
        _restore(rel, entry)


def pack():
    """Compress and split LARGE_FILES into ARCHIVE_DIR, write the manifest."""
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    manifest = {}
    for rel in LARGE_FILES:
        src = os.path.join(DATA_DIR, rel)
        base = os.path.basename(rel) + ".xz"
        # remove old parts of this file
        for name in os.listdir(ARCHIVE_DIR):
            if name.startswith(base + ".part"):
                os.remove(os.path.join(ARCHIVE_DIR, name))

        print(f"packing {rel} ...", file=sys.stderr, flush=True)
        sha = hashlib.sha256()
        parts = []
        state = {"fh": None, "written": 0}

        def write(data):
            while data:
                if state["fh"] is None or state["written"] >= PART_SIZE:
                    if state["fh"] is not None:
                        state["fh"].close()
                    name = f"{base}.part{len(parts):02d}"
                    parts.append(name)
                    state["fh"] = open(os.path.join(ARCHIVE_DIR, name), "wb")
                    state["written"] = 0
                n = min(len(data), PART_SIZE - state["written"])
                state["fh"].write(data[:n])
                state["written"] += n
                data = data[n:]

        comp = lzma.LZMACompressor(preset=6)
        with open(src, "rb") as f:
            while True:
                block = f.read(CHUNK)
                if not block:
                    break
                sha.update(block)
                write(comp.compress(block))
        write(comp.flush())
        state["fh"].close()

        manifest[rel.replace(os.sep, "/")] = {
            "size": os.path.getsize(src),
            "sha256": sha.hexdigest(),
            "parts": parts,
        }

    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        pack()
    else:
        ensure_data()
