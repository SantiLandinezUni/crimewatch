"""Tests for crimewatch.config: paths, the CRIMEWATCH_DATA_DIR override and the constants."""

import importlib

import pytest

from crimewatch import config


@pytest.fixture
def reload_config(monkeypatch):
    """Reload config after a test changes environment variables, and restore it afterwards."""
    yield lambda: importlib.reload(config)
    monkeypatch.delenv("CRIMEWATCH_DATA_DIR", raising=False)
    importlib.reload(config)  # back to the default paths for the other tests


def test_project_root_contains_pyproject():
    assert (config.PROJECT_ROOT / "pyproject.toml").exists()


def test_default_paths_are_inside_the_project(monkeypatch, reload_config):
    monkeypatch.delenv("CRIMEWATCH_DATA_DIR", raising=False)
    cfg = reload_config()
    assert cfg.DATA_DIR == cfg.PROJECT_ROOT / "data"
    for path in [cfg.RAW_DIR, cfg.FRAMES_DIR, cfg.FEATURES_DIR, cfg.SPLITS_DIR, cfg.ANNOTATIONS_DIR,
                 cfg.RESULTS_DIR, cfg.FIGURES_DIR, cfg.CHECKPOINTS_DIR]:
        assert path.is_absolute()
        assert path.is_relative_to(cfg.PROJECT_ROOT)


def test_env_var_moves_only_the_big_data(monkeypatch, reload_config, tmp_path):
    monkeypatch.setenv("CRIMEWATCH_DATA_DIR", str(tmp_path))
    cfg = reload_config()
    scratch = tmp_path.resolve()  # on macOS /var/... resolves to /private/var/...
    assert cfg.DATA_DIR == scratch
    assert cfg.RAW_DIR == scratch / "raw"
    assert cfg.FRAMES_DIR == scratch / "frames"
    assert cfg.FEATURES_DIR == scratch / "features"
    # Committed files stay in the repo, so every cluster job uses the same split.
    assert cfg.SPLITS_DIR == cfg.PROJECT_ROOT / "data" / "splits"
    assert cfg.ANNOTATIONS_DIR == cfg.PROJECT_ROOT / "data" / "annotations"


def test_class_names():
    assert len(config.CLASS_NAMES) == 14  # Normal + 13 crime classes
    assert len(set(config.CLASS_NAMES)) == 14
    assert config.CLASS_NAMES[0] == "Normal"


def test_constants():
    assert config.SEED == 42
    assert config.FPS == 2
    assert config.IMG_SIZE == 224
    assert config.SEGMENT_LEN == 16
