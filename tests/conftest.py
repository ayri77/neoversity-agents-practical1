"""Спільне для всіх тестів."""

import pytest

import config


@pytest.fixture(autouse=True)
def runs_dir(tmp_path, monkeypatch):
    """Результати запитів і оверлей видалень — у тимчасовій теці кожного тесту.

    Без цього тест delete_records позначив би рядки в справжньому runs/deletions.json,
    і наступний живий прогін агента бачив би вже «видалені» дані.
    """
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "DELETIONS_PATH", tmp_path / "deletions.json")
    return tmp_path
