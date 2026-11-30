"""Cross-platform loading helpers for Lightning checkpoints."""

from contextlib import contextmanager
import os
import pathlib


@contextmanager
def portable_checkpoint_paths():
    """Temporarily map serialized POSIX paths when loading on Windows."""
    if os.name != "nt":
        yield
        return

    original_posix_path = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    try:
        yield
    finally:
        pathlib.PosixPath = original_posix_path


def load_lightning_model(model_class, checkpoint, map_location):
    """Load old and new I2Diff checkpoints on either Windows or POSIX."""
    with portable_checkpoint_paths():
        return model_class.load_from_checkpoint(
            checkpoint, map_location=map_location)
