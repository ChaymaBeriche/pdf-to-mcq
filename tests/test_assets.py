"""Tests of the metric handling in the asset scripts, without network or user caches."""

from pathlib import Path

import pytest

from scripts import download_assets, verify_offline


@pytest.fixture
def downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Use an empty cache and a fake download, and return the list of downloaded metrics."""
    names: list[str] = []

    def fake_load(metric: str) -> None:
        names.append(metric)
        folder = tmp_path / "evaluate_modules/metrics" / f"evaluate-metric--{metric}" / "hash"
        folder.mkdir(parents=True)
        (folder / f"{metric}.py").touch()

    monkeypatch.setattr(download_assets.evaluate_config, "HF_MODULES_CACHE", str(tmp_path))
    monkeypatch.setattr(download_assets.evaluate, "load", fake_load)
    return names


def test_fetch_metric_downloads_once(downloads: list[str]) -> None:
    [folder] = download_assets.fetch_metric("rouge")
    download_assets.fetch_metric("rouge")

    assert downloads == ["rouge"]
    assert folder.is_dir()


def test_every_downloaded_metric_is_verified() -> None:
    verified = {name for name, _ in verify_offline.CHECKS if name.startswith("evaluate:")}

    assert verified == {f"evaluate:{metric}" for metric in download_assets.METRICS}


def test_every_downloaded_nltk_package_is_verified() -> None:
    verified = {name for name, _ in verify_offline.CHECKS if name.startswith("nltk:")}

    assert verified == {f"nltk:{package}" for package in download_assets.NLTK_PACKAGES}


def test_meteor_and_its_nltk_packages_are_downloaded() -> None:
    assert "meteor" in download_assets.METRICS
    assert {"wordnet", "omw-1.4", "punkt_tab"} <= set(download_assets.NLTK_PACKAGES)


def test_every_downloaded_model_is_verified() -> None:
    verified = {name for name, _ in verify_offline.CHECKS}

    assert set(download_assets.HF_MODELS) <= verified
    assert "deepset/roberta-base-squad2" in download_assets.HF_MODELS
