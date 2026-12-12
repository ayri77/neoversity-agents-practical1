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
    # траєкторія для здачі — лише з живого прогону, тест її не перезаписує
    monkeypatch.setattr(config, "TRAJECTORY_PATH", tmp_path / "trajectory.json")
    # індекс бази знань — теж у тимчасовій теці: тест не зіпсує справжній chroma_db
    monkeypatch.setattr(config, "CHROMA_PATH", tmp_path / "chroma_db")
    # стан прогонів P&E — теж: тест не допише потоки в справжній runs/checkpoints.sqlite
    monkeypatch.setattr(config, "CHECKPOINT_PATH", tmp_path / "checkpoints.sqlite")
    # і стан ReAct-агента з паузами перед видаленням
    monkeypatch.setattr(config, "AGENT_CHECKPOINT_PATH", tmp_path / "agent_checkpoints.sqlite")
    return tmp_path
