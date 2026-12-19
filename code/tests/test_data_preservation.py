"""Check that protected writes preserve existing data and never publish partial results."""

import subprocess
import tarfile
from pathlib import Path

import pytest

from scripts import fetch_data
from voting_metrics_main_code.replication import new_data_file


@pytest.mark.parametrize("destination_kind", ["file", "symlink", "dangling_symlink"])
def test_data_files_require_manual_removal_before_replacement(
    tmp_path: Path, destination_kind: str
) -> None:
    original = tmp_path / "original.json"
    original.write_text("preserved")
    destination = original
    if destination_kind != "file":
        destination = tmp_path / "result.json"
        destination.symlink_to(
            original if destination_kind == "symlink" else tmp_path / "missing.json"
        )

    with pytest.raises(FileExistsError, match="manually"):
        with new_data_file(destination) as temporary:
            temporary.write_text("replacement")

    assert original.read_text() == "preserved"
    assert not (tmp_path / "missing.json").exists()


def test_data_publication_preserves_a_result_created_during_computation(tmp_path: Path) -> None:
    destination = tmp_path / "result.json"
    with pytest.raises(FileExistsError, match="manually"):
        with new_data_file(destination) as temporary:
            temporary.write_text("this run")
            destination.write_text("concurrent run")

    assert destination.read_text() == "concurrent run"
    assert list(tmp_path.iterdir()) == [destination]


def test_failed_data_writes_leave_no_partial_result(tmp_path: Path) -> None:
    destination = tmp_path / "result.json"
    with pytest.raises(RuntimeError):
        with new_data_file(destination) as temporary:
            temporary.write_text("incomplete")
            raise RuntimeError("calculation failed")

    assert not list(tmp_path.iterdir())


def test_failed_scottish_checkout_leaves_no_partial_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "scot-elex"

    def fail_checkout(command: list[str], *, check: bool) -> None:
        if command[1] == "clone":
            checkout = Path(command[-1])
            checkout.mkdir()
            (checkout / "incomplete.csv").write_text("partial checkout")
            return

        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(fetch_data.subprocess, "run", fail_checkout)

    with pytest.raises(subprocess.CalledProcessError):
        fetch_data.fetch_scottish_data(destination)

    assert not list(tmp_path.iterdir())


def test_extract_profiles_accepts_vkp_and_extracts_preference_dfs(tmp_path: Path) -> None:
    source = tmp_path / "src"
    sample_profile = source / "preference_profiles/04_04/setting/profile_0.vkp"
    sample_utility = source / "preference_dfs/04_04/setting/profile_0_utilities.csv"
    sample_profile.parent.mkdir(parents=True)
    sample_utility.parent.mkdir(parents=True)
    sample_profile.write_bytes(b"vkp-bytes")
    sample_utility.write_text(",A1\nbloc_1,1.0\n")

    profiles_archive = tmp_path / "preference_profiles.tar.xz"
    dfs_archive = tmp_path / "preference_dfs.tar.xz"
    with tarfile.open(profiles_archive, "w:xz") as handle:
        handle.add(source / "preference_profiles", arcname="preference_profiles")
    with tarfile.open(dfs_archive, "w:xz") as handle:
        handle.add(source / "preference_dfs", arcname="preference_dfs")

    out_profiles = tmp_path / "out/preference_profiles"
    out_dfs = tmp_path / "out/preference_dfs"
    fetch_data.extract_profiles(profiles_archive, out_profiles)
    fetch_data.extract_preference_dfs(dfs_archive, out_dfs)

    assert (out_profiles / "04_04/setting/profile_0.vkp").read_bytes() == b"vkp-bytes"
    assert (out_dfs / "04_04/setting/profile_0_utilities.csv").read_text() == ",A1\nbloc_1,1.0\n"
