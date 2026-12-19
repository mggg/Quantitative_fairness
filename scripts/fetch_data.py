"""Retrieve optional replication inputs without replacing existing data."""

import argparse
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOTTISH_REVISION = "304b0842b54f0fe89441757424106be8a991f57f"


def _extract_tar_xz(
    archive: Path,
    destination: Path,
    *,
    root_name: str,
    expected_suffixes: tuple[str, ...],
    empty_message: str,
) -> None:
    """Extract a rooted tar.xz archive into a temporary sibling and publish atomically.

    Args:
        archive (Path): Compressed tar archive rooted at ``root_name``.
        destination (Path): New directory at which to publish the extracted tree.
        root_name (str): Required top-level directory name inside the archive.
        expected_suffixes (tuple[str, ...]): File suffixes proving the archive is nonempty.
        empty_message (str): Error message raised if no matching files are present.

    Raises:
        FileExistsError: The destination exists before extraction or appears before publication.
        ValueError: The archive contains unexpected paths or entry types, or lacks expected files.
        tarfile.TarError: The archive cannot be read or an entry fails the extraction filter.
        OSError: The archive cannot be opened or its files cannot be extracted or published.
    """
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Preserving existing directory: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".qf-extract-", dir=destination.parent) as temporary:
        with tarfile.open(archive, "r:xz") as handle:
            for member in handle:
                parts = Path(member.name).parts
                if not parts or parts[0] != root_name or ".." in parts:
                    raise ValueError(f"Unexpected archive path: {member.name}")
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unexpected archive entry: {member.name}")

                handle.extract(member, temporary, filter="data")

        extracted = Path(temporary) / root_name
        if not any(
            path.is_file() and path.suffix in expected_suffixes for path in extracted.rglob("*")
        ):
            raise ValueError(empty_message)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Preserving existing directory: {destination}")

        extracted.rename(destination)


def extract_profiles(archive: Path, destination: Path) -> None:
    """Extract BT profiles into a temporary sibling and publish only a complete, new directory.

    Args:
        archive (Path): Compressed tar archive containing the preference_profiles directory.
        destination (Path): New directory at which to publish the extracted profiles.

    Raises:
        FileExistsError: The destination exists before extraction or appears before publication.
        ValueError: The archive contains unexpected paths or entry types, or contains no profile
            VKP or CSV files.
        tarfile.TarError: The archive cannot be read or an entry fails the extraction filter.
        OSError: The archive cannot be opened or its files cannot be extracted or published.
    """
    _extract_tar_xz(
        archive,
        destination,
        root_name="preference_profiles",
        expected_suffixes=(".vkp", ".csv"),
        empty_message="Archive contains no preference profiles",
    )


def extract_preference_dfs(archive: Path, destination: Path) -> None:
    """Extract BT utility tables into a temporary sibling and publish atomically.

    Args:
        archive (Path): Compressed tar archive containing the preference_dfs directory.
        destination (Path): New directory at which to publish the extracted utility CSVs.

    Raises:
        FileExistsError: The destination exists before extraction or appears before publication.
        ValueError: The archive contains unexpected paths or entry types, or contains no utility
            CSVs.
        tarfile.TarError: The archive cannot be read or an entry fails the extraction filter.
        OSError: The archive cannot be opened or its files cannot be extracted or published.
    """
    _extract_tar_xz(
        archive,
        destination,
        root_name="preference_dfs",
        expected_suffixes=(".csv",),
        empty_message="Archive contains no preference utility files",
    )


def _is_lfs_pointer(path: Path) -> bool:
    """Return True when a tracked file still contains a Git LFS pointer stub."""
    with path.open("rb") as archive_file:
        return archive_file.read(80).startswith(b"version https://git-lfs.github.com/spec/v1")


def fetch_scottish_data(destination: Path) -> None:
    """Clone the recorded Scottish dataset revision and publish its completed checkout.

    Args:
        destination (Path): New dataset directory whose parent already exists.

    Raises:
        FileExistsError: The destination exists when the checkout is ready to publish.
        subprocess.CalledProcessError: Cloning or checking out the recorded revision fails.
        OSError: The temporary checkout cannot be created or published.
    """
    with tempfile.TemporaryDirectory(prefix=".qf-fetch-", dir=destination.parent) as temporary:
        checkout = Path(temporary) / "scot-elex"
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "https://github.com/mggg/scot-elex.git",
                str(checkout),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--detach", SCOTTISH_REVISION], check=True
        )

        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Preserving existing data at {destination}")

        checkout.rename(destination)


def main() -> None:
    """Retrieve the selected dataset using the command-line destination and provenance settings.

    Raises:
        SystemExit: CLI options, destination selection, or archived-input checks are invalid.
        FileExistsError: A destination appears before the retrieved data can be published.
        subprocess.CalledProcessError: Cloning or checking out the Scottish dataset fails.
        OSError: A required input cannot be read or the retrieved data cannot be written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("bt", "scottish"))
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    destination = args.destination or ROOT / "data" / (
        "preference_profiles" if args.dataset == "bt" else "scot-elex"
    )
    if destination.exists() or destination.is_symlink():
        parser.error(
            f"Preserving existing data at {destination}; use another --destination if needed"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)

    if args.dataset == "scottish":
        fetch_scottish_data(destination)
        return

    archive = ROOT / "data/preference_profiles.tar.xz"
    dfs_archive = ROOT / "data/preference_dfs.tar.xz"
    dfs_destination = destination.parent / "preference_dfs"

    if dfs_archive.exists() and (dfs_destination.exists() or dfs_destination.is_symlink()):
        parser.error(
            f"Preserving existing data at {dfs_destination}; use another --destination if needed"
        )

    lfs_pointers = [
        f"data/{path.name}"
        for path in (archive, dfs_archive)
        if path.exists() and _is_lfs_pointer(path)
    ]
    if lfs_pointers:
        include_arg = ",".join(lfs_pointers)
        parser.error(f"BT archive is an LFS pointer. Run git lfs pull --include={include_arg}")

    extract_profiles(archive, destination)
    if dfs_archive.exists():
        extract_preference_dfs(dfs_archive, dfs_destination)


if __name__ == "__main__":
    main()
