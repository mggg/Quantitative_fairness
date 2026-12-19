"""Repository root, protected data writes, and reproducible task seeds."""

import hashlib
import os
import random
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from votekit import RankProfile

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def new_data_file(path: Path) -> Generator[Path, None, None]:
    """Publish a completed data file without replacing an existing destination.

    Write to the yielded temporary path. Successful exit publishes it with a hard link that
    also refuses destinations created concurrently. An exception discards the temporary file.

    Args:
        path (Path): Destination for a profile, preference interval dataframe, or result file.

    Yields:
        Path: Temporary path to write; published at the destination on successful exit.

    Raises:
        FileExistsError: The destination exists. Move it manually before recomputing.
        OSError: The temporary file cannot be written or linked into place.
    """
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Move the existing data file manually before recomputing: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".qf-write-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        yield staged

        # Linking publishes the complete file and fails if another writer created the destination.
        try:
            os.link(staged, path)
        except FileExistsError:
            raise FileExistsError(
                f"Move the existing data file manually before recomputing: {path}"
            ) from None


def task_seed(*identity: object, seed: int = 0) -> int:
    """Derive a reproducible seed from the experiment settings and sample identity.

    Args:
        *identity (object): Task identifiers with stable representations across processes.
        seed (int, optional): Base seed for the experiment. Defaults to 0.

    Returns:
        int: Seed for a task independent of worker count and scheduling.
    """
    task_key = repr((seed, identity)).encode()
    return int.from_bytes(hashlib.sha256(task_key).digest()[:16], "big")


def seed_task(*identity: object, seed: int = 0) -> None:
    """Seed each task independently of worker count, scheduling, and resume order.

    Updates Python's random state and NumPy's legacy random state. It does not seed separate
    numpy.random.Generator instances. Task identifiers need stable repr values across runs.

    Args:
        seed (int, optional): Base seed supplied by the workflow. Defaults to 0.
        *identity (object): Stable identifiers for the experiment and individual task.
    """
    # Retain the first 32 digest bits used by the historical Python and NumPy streams.
    value = task_seed(*identity, seed=seed) >> 96
    random.seed(value)
    np.random.seed(value)


def profile_paths(folder: Path) -> list[Path]:
    """List BT samples in lexical order, using one file format per experiment folder.

    Args:
        folder (Path): Directory containing generated VKPs or archived profile CSVs.

    Returns:
        list[Path]: Profile paths in the order used for the score arrays.

    Raises:
        ValueError: The folder mixes generated and archived samples.
    """
    profiles = sorted(folder.glob("*.vkp"))
    archived = sorted(folder.glob("profile_*.csv"))
    if profiles and archived:
        raise ValueError(f"Keep archived CSVs and generated VKPs in separate folders: {folder}")

    return profiles or archived


def cleaned_profile_path(data_root: Path, election: str) -> Path:
    """Locate the rebuilt VKP for a district or the original CSV supplied with the repository."""
    path = data_root / f"{election}_cleaned_votekit.vkp"
    return path if path.exists() else path.with_suffix(".csv")


def load_rank_profile(path: Path) -> RankProfile:
    """Read a generated VKP or an original VoteKit CSV without rewriting the input.

    Args:
        path (Path): Ranked election profile.

    Returns:
        RankProfile: The ballots, weights and candidate roster stored in the file.
    """
    if path.suffix == ".csv":
        return RankProfile.from_csv(path)

    profile = RankProfile.from_vkp(path)
    if not isinstance(profile, RankProfile):
        raise ValueError(f"Expected a ranked profile in {path}")
    return profile
