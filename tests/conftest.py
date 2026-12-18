import shutil
from pathlib import Path

import pytest

from chatbot.config import load_app_config
from chatbot.api import Platform

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def app_root(tmp_path):
    """A private copy of config + knowledge so tests can edit documents freely."""
    for d in ("config", "knowledge"):
        shutil.copytree(ROOT / d, tmp_path / d)
    return tmp_path


@pytest.fixture
def platform(app_root, monkeypatch):
    monkeypatch.setenv("CHATBOT_DATA_DIR", str(app_root / "data"))
    return Platform(load_app_config(app_root), session_secret="test-secret")


@pytest.fixture
def rt(platform):
    return platform.tenants["acme"]
