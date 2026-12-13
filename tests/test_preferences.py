import json
from dataclasses import replace
from pathlib import Path

import pytest

from ragapp.config import Settings
from ragapp.preferences import PreferencesFileError, load_preferences, save_preferences


def test_preferences_roundtrip_without_saving_api_key(tmp_path: Path):
    settings_path = tmp_path / "settings.json"
    initial = replace(
        Settings.from_env(),
        openrouter_api_key="secret-test-key",
        user_settings_file=settings_path,
    )
    customized = replace(
        initial,
        llm_provider="extractive",
        openrouter_model="provider/custom-model",
        chunk_size=1200,
        chunk_overlap=150,
        top_k=8,
    )

    save_preferences(customized)

    saved_text = settings_path.read_text(encoding="utf-8")
    saved_json = json.loads(saved_text)
    restored = load_preferences(
        replace(
            Settings.from_env(),
            user_settings_file=settings_path,
            openrouter_api_key=None,
        )
    )

    assert "secret-test-key" not in saved_text
    assert "openrouter_api_key" not in saved_json["preferences"]
    assert restored.llm_provider == "extractive"
    assert restored.openrouter_model == "provider/custom-model"
    assert restored.chunk_size == 1200
    assert restored.chunk_overlap == 150
    assert restored.top_k == 8
    assert restored.openrouter_api_key is None


def test_missing_preferences_use_environment_settings(tmp_path: Path):
    settings = replace(
        Settings.from_env(),
        openrouter_model="provider/from-env",
        user_settings_file=tmp_path / "missing.json",
    )

    assert load_preferences(settings) is settings


def test_invalid_preferences_are_reported(tmp_path: Path):
    settings_path = tmp_path / "settings.json"
    settings_path.write_text("{", encoding="utf-8")

    with pytest.raises(PreferencesFileError, match="Could not read settings file"):
        load_preferences(replace(Settings.from_env(), user_settings_file=settings_path))
