import os

from auditor.env import find_env_file, load_env
from auditor.llm_client import OpenAICompatibleLLMClient


def test_load_env_sets_values_and_keeps_existing(tmp_path, monkeypatch):
    key = "AUDITOR_TEST_LOAD_KEY"
    monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"{key}=from-file\n", encoding="utf-8")

    assert load_env(env_file) == env_file
    assert os.environ[key] == "from-file"

    monkeypatch.setenv(key, "from-shell")
    load_env(env_file)
    assert os.environ[key] == "from-shell"

    load_env(env_file, override=True)
    assert os.environ[key] == "from-file"
    os.environ.pop(key, None)


def test_load_env_handles_export_quotes_and_comments(tmp_path):
    key = "AUDITOR_TEST_EXPORT_KEY"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        f"export {key}=\"quoted value\"\n"
        "AUDITOR_TEST_OTHER='single quoted'\n"
        "AUDITOR_TEST_MODEL=gpt-test # inline comment\n",
        encoding="utf-8",
    )

    load_env(env_file)
    assert os.environ[key] == "quoted value"
    assert os.environ["AUDITOR_TEST_OTHER"] == "single quoted"
    assert os.environ["AUDITOR_TEST_MODEL"] == "gpt-test"
    for name in (key, "AUDITOR_TEST_OTHER", "AUDITOR_TEST_MODEL"):
        os.environ.pop(name, None)


def test_load_env_finds_nearest_file(tmp_path, monkeypatch):
    key = "AUDITOR_TEST_PARENT_KEY"
    (tmp_path / ".env").write_text(f"{key}=parent\n", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    monkeypatch.delenv(key, raising=False)

    loaded = load_env()
    assert loaded == tmp_path / ".env"
    assert os.environ[key] == "parent"
    os.environ.pop(key, None)


def test_load_env_missing_returns_none(tmp_path):
    assert load_env(tmp_path / "missing.env") is None
    assert find_env_file(tmp_path) is None


def test_openai_client_loads_dotenv(tmp_path, monkeypatch):
    key = "OPENAI_API_KEY"
    monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(f"{key}=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    try:
        client = OpenAICompatibleLLMClient(provider="openai")
        assert client.api_key == "from-dotenv"
    finally:
        os.environ.pop(key, None)
