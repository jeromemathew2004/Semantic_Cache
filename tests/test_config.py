import os
import sys

import pytest
from pydantic import ValidationError

from app.cache import DEFAULT_MAX_SIZE, DEFAULT_SNAPSHOT_PATH, SIMILARITY_THRESHOLD
from app.config import (
    DEFAULT_POSTGRES_DIMENSION,
    DEFAULT_POSTGRES_TABLE,
    Settings,
    build_backend,
    describe,
)
from app.storage import InMemoryBackend

# `Settings` reads a .env file if one exists, which would make these tests
# depend on the developer's machine. Point it at a path that never exists so
# every test starts from a known baseline.
NO_ENV_FILE = {"_env_file": None}


@pytest.fixture(autouse=True)
def clear_semcache_env(monkeypatch):
    for name in [n for n in os.environ if n.startswith("SEMCACHE_")]:
        monkeypatch.delenv(name, raising=False)


# --- defaults -------------------------------------------------------------


def test_defaults_reproduce_the_pre_config_behaviour():
    settings = Settings(**NO_ENV_FILE)
    assert settings.threshold == SIMILARITY_THRESHOLD
    assert settings.max_size == DEFAULT_MAX_SIZE
    assert settings.backend == "memory"
    assert settings.effective_snapshot_path == DEFAULT_SNAPSHOT_PATH


def test_mirrored_postgres_defaults_have_not_drifted():
    # DEFAULT_POSTGRES_TABLE / _DIMENSION are duplicated in app/config.py rather
    # than imported, so that importing config doesn't pull in psycopg. This is
    # the guard that keeps the duplicates honest.
    from app.postgres import DEFAULT_DIMENSION, DEFAULT_TABLE

    assert DEFAULT_POSTGRES_TABLE == DEFAULT_TABLE
    assert DEFAULT_POSTGRES_DIMENSION == DEFAULT_DIMENSION


# --- environment overrides ------------------------------------------------


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("SEMCACHE_THRESHOLD", "0.7")
    monkeypatch.setenv("SEMCACHE_MAX_SIZE", "50")
    settings = Settings(**NO_ENV_FILE)
    assert settings.threshold == 0.7
    assert settings.max_size == 50


def test_existing_increment_7_and_11_env_names_still_work(monkeypatch):
    # These were read directly by OllamaProvider and PostgresBackend before this
    # increment. The SEMCACHE_ prefix plus field name reproduces them exactly,
    # so adopting Settings is not a breaking change for anyone already using them.
    monkeypatch.setenv("SEMCACHE_LLM_MODEL", "llama3.2:3b")
    monkeypatch.setenv("SEMCACHE_LLM_HOST", "http://elsewhere:11434")
    monkeypatch.setenv("SEMCACHE_POSTGRES_DSN", "postgresql://u:p@h:5432/db")
    settings = Settings(**NO_ENV_FILE)
    assert settings.llm_model == "llama3.2:3b"
    assert settings.llm_host == "http://elsewhere:11434"
    assert settings.postgres_dsn == "postgresql://u:p@h:5432/db"


def test_dotenv_file_is_read(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("SEMCACHE_MAX_SIZE=123\n", encoding="utf-8")
    assert Settings(_env_file=env_file).max_size == 123


def test_real_environment_beats_the_dotenv_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("SEMCACHE_MAX_SIZE=123\n", encoding="utf-8")
    monkeypatch.setenv("SEMCACHE_MAX_SIZE", "456")
    assert Settings(_env_file=env_file).max_size == 456


# --- validation -----------------------------------------------------------


def test_threshold_above_one_is_rejected(monkeypatch):
    monkeypatch.setenv("SEMCACHE_THRESHOLD", "1.5")
    with pytest.raises(ValidationError):
        Settings(**NO_ENV_FILE)


def test_negative_threshold_is_rejected(monkeypatch):
    monkeypatch.setenv("SEMCACHE_THRESHOLD", "-0.1")
    with pytest.raises(ValidationError):
        Settings(**NO_ENV_FILE)


def test_zero_max_size_is_rejected(monkeypatch):
    monkeypatch.setenv("SEMCACHE_MAX_SIZE", "0")
    with pytest.raises(ValidationError):
        Settings(**NO_ENV_FILE)


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("SEMCACHE_BACKEND", "cassandra")
    with pytest.raises(ValidationError):
        Settings(**NO_ENV_FILE)


def test_postgres_backend_without_a_dsn_fails_at_startup(monkeypatch):
    # The whole point of validating here is that this surfaces at boot with an
    # actionable message, rather than as a connection error on the first request.
    monkeypatch.setenv("SEMCACHE_BACKEND", "postgres")
    with pytest.raises(ValidationError, match="SEMCACHE_POSTGRES_DSN"):
        Settings(**NO_ENV_FILE)


# --- snapshot policy ------------------------------------------------------


def test_snapshotting_is_on_by_default_for_the_memory_backend():
    assert Settings(**NO_ENV_FILE).effective_snapshot_path == DEFAULT_SNAPSHOT_PATH


def test_snapshotting_is_off_by_default_for_postgres(monkeypatch):
    monkeypatch.setenv("SEMCACHE_BACKEND", "postgres")
    monkeypatch.setenv("SEMCACHE_POSTGRES_DSN", "postgresql://u:p@h:5432/db")
    assert Settings(**NO_ENV_FILE).effective_snapshot_path is None


def test_an_explicit_snapshot_path_wins_for_either_backend(monkeypatch):
    monkeypatch.setenv("SEMCACHE_BACKEND", "postgres")
    monkeypatch.setenv("SEMCACHE_POSTGRES_DSN", "postgresql://u:p@h:5432/db")
    monkeypatch.setenv("SEMCACHE_SNAPSHOT_PATH", "custom.json")
    assert str(Settings(**NO_ENV_FILE).effective_snapshot_path) == "custom.json"


def test_empty_snapshot_path_means_disabled(monkeypatch):
    # Environment variables have no null, so `SEMCACHE_SNAPSHOT_PATH=` is the
    # natural way to say "off". Without special handling pydantic turns "" into
    # Path("."), and the service tries to snapshot a directory — which is how
    # the first `docker compose up` actually behaved.
    monkeypatch.setenv("SEMCACHE_SNAPSHOT_PATH", "")
    assert Settings(**NO_ENV_FILE).effective_snapshot_path == DEFAULT_SNAPSHOT_PATH
    assert Settings(**NO_ENV_FILE).snapshot_path is None


def test_whitespace_only_snapshot_path_means_disabled(monkeypatch):
    monkeypatch.setenv("SEMCACHE_SNAPSHOT_PATH", "   ")
    assert Settings(**NO_ENV_FILE).snapshot_path is None


def test_empty_postgres_dsn_is_treated_as_unset(monkeypatch):
    monkeypatch.setenv("SEMCACHE_BACKEND", "postgres")
    monkeypatch.setenv("SEMCACHE_POSTGRES_DSN", "")
    with pytest.raises(ValidationError, match="SEMCACHE_POSTGRES_DSN"):
        Settings(**NO_ENV_FILE)


# --- factory --------------------------------------------------------------


def test_build_backend_returns_the_in_memory_backend_by_default():
    assert isinstance(build_backend(Settings(**NO_ENV_FILE)), InMemoryBackend)


def test_building_a_memory_backend_does_not_import_psycopg(monkeypatch):
    # psycopg is an optional dependency: a deployment using the default backend
    # should never load it. The import in build_backend is inside the postgres
    # branch precisely so this holds — this test is what stops that regressing.
    monkeypatch.delitem(sys.modules, "psycopg", raising=False)
    monkeypatch.delitem(sys.modules, "app.postgres", raising=False)
    build_backend(Settings(**NO_ENV_FILE))
    assert "psycopg" not in sys.modules


# --- describe -------------------------------------------------------------


def test_describe_redacts_the_dsn_password(monkeypatch):
    monkeypatch.setenv("SEMCACHE_BACKEND", "postgres")
    monkeypatch.setenv("SEMCACHE_POSTGRES_DSN", "postgresql://user:hunter2@db:5432/x")
    summary = describe(Settings(**NO_ENV_FILE))
    assert "hunter2" not in summary
    assert "***" in summary


def test_describe_reports_the_key_settings():
    summary = describe(Settings(**NO_ENV_FILE))
    assert "backend=memory" in summary
    assert "threshold=0.8" in summary
