"""Explicit preparation and local loading of the M03 GloVe resource."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from gensim.models import KeyedVectors

MODEL = "glove-wiki-gigaword-50"
ARCHIVE = MODEL + ".gz"
SOURCE = f"https://github.com/RaRe-Technologies/gensim-data/releases/download/{MODEL}/{ARCHIVE}"
ARCHIVE_MD5 = "c289bc5d7f2f02c6dc9f2f9b67641813"  # Published release checksum
DEFAULT_CACHE = Path("data/models")


def load_glove(cache=DEFAULT_CACHE):
    path = Path(cache) / (MODEL + ".kv")
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. From the model root run: uv run --group m3 python -m lib.glove"
        )
    words = KeyedVectors.load(str(path), mmap="r")
    if len(words) != 400_000 or words.vector_size != 50:
        raise ValueError(f"Unexpected vocabulary or dimensions in {path}")
    return words


def prepare_glove(cache=DEFAULT_CACHE):
    cache = Path(cache)
    destination = cache / (MODEL + ".kv")
    if destination.exists():
        load_glove(cache)
        return destination

    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as work:
        archive = Path(work) / ARCHIVE
        with urlopen(SOURCE, timeout=60) as response, archive.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
        with archive.open("rb") as source:
            digest = hashlib.file_digest(source, "md5").hexdigest()
        if digest != ARCHIVE_MD5:
            raise ValueError(f"Checksum mismatch for {ARCHIVE}")

        words = KeyedVectors.load_word2vec_format(str(archive), binary=False)
        if len(words) != 400_000 or words.vector_size != 50:
            raise ValueError(f"Unexpected vocabulary or dimensions in {ARCHIVE}")
        converted = Path(work) / destination.name
        words.save(str(converted), separately=[])
        converted.replace(destination)
    return destination


if __name__ == "__main__":
    print(prepare_glove())
