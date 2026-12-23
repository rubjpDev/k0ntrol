import io
import stat
import subprocess

import pytest
import yaml
from rich.console import Console

from k0ntrol.config import load_config
from k0ntrol.credentials import credentials_path
from k0ntrol.frontends import setup as screens
from k0ntrol.frontends.prompt import Prompt
from k0ntrol.frontends.setup import (
    run_project_setup,
    detect_vcs,
    run_provider_setup,
    suggest_test_command,
)


def make_console():
    return Console(file=io.StringIO(), record=True, width=100, color_system=None)


def make_prompt(console, *answers):
    pending = list(answers)

    def read(_prompt):
        return pending.pop(0)

    prompt = Prompt(console, commands={}, tty=False, read_input=read)
    prompt.pending = pending
    return prompt


def screen(console):
    return console.export_text()


def fake_secret(value):
    asked = []

    def read(label):
        asked.append(label)
        return value

    read.asked = asked
    return read


def no_secret(_label):
    raise AssertionError("no secret expected")


def user_config(home):
    return yaml.safe_load((home / ".k0ntrol" / "config.yaml").read_text())


# --- project setup -------------------------------------------------------------


@pytest.mark.parametrize(
    "marker, command",
    [
        ("package.json", "npm test"),
        ("go.mod", "go test ./..."),
        ("Cargo.toml", "cargo test"),
    ],
)
def test_suggest_test_command_by_marker_file(tmp_path, marker, command):
    (tmp_path / marker).write_text("")

    assert suggest_test_command(tmp_path) == command


def test_pytest_in_the_lockfile_suggests_uv_run_pytest(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "pytest"\n')

    assert suggest_test_command(tmp_path) == "uv run pytest -q"


@pytest.mark.parametrize(
    "pyproject",
    [
        '[project]\ndependencies = ["pytest>=8"]\n',
        '[project.optional-dependencies]\ntest = ["pytest"]\n',
        '[dependency-groups]\ndev = ["pytest"]\n',
    ],
)
def test_pytest_declared_in_pyproject_suggests_plain_pytest(tmp_path, pyproject):
    (tmp_path / "pyproject.toml").write_text(pyproject)

    assert suggest_test_command(tmp_path) == "pytest -q"


def test_a_python_repo_that_never_mentions_pytest_gets_no_suggestion(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["rich"]\n')
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "rich"\n')

    assert suggest_test_command(tmp_path) is None


def test_suggest_test_command_without_a_marker(tmp_path):
    assert suggest_test_command(tmp_path) is None


def test_project_setup_writes_the_answers(tmp_path):
    root = tmp_path / "shop"
    root.mkdir()
    (root / "uv.lock").write_text('[[package]]\nname = "pytest"\n')
    console = make_console()

    path = run_project_setup(root, make_prompt(console, "1", "1", "1", "1"), console)

    assert path == root / ".k0-mem" / "config.yaml"
    text = path.read_text()
    assert text.startswith("# Project overrides.")
    assert yaml.safe_load(text) == {
        "vcs": "github",
        "tracker": "github",
        "base_branch": "main",
        "test_cmd": "uv run pytest -q",
    }
    assert (root / ".k0-mem" / "General_mem" / "Mem.md").exists()
    assert load_config(root, home_dir=tmp_path / "home")["test_cmd"] == "uv run pytest -q"
    out = screen(console)
    assert "Set up k0 for shop" in out
    assert "Saved .k0-mem/config.yaml" in out


def saved(root):
    return yaml.safe_load((root / ".k0-mem/config.yaml").read_text())


def test_a_coming_soon_tracker_cannot_be_picked(tmp_path):
    """Coming-soon rows are shown but disabled: no key selects them (#204)."""
    console = make_console()

    run_project_setup(
        tmp_path, make_prompt(console, "github", "jira", "github", "1", "1", "pytest"), console
    )

    assert saved(tmp_path)["tracker"] == "github"


def test_a_coming_soon_host_cannot_be_picked(tmp_path):
    console = make_console()
    seen = []
    prompt = make_prompt(console, "bitbucket", "github", "github", "1", "1", "pytest")
    choose = prompt.choose
    prompt.choose = lambda question, options, disabled=(): (
        seen.append(set(disabled)) or choose(question, options, disabled=disabled)
    )

    run_project_setup(tmp_path, prompt, console)

    assert seen[0] == {"gitlab", "bitbucket"}
    assert seen[1] == {"linear", "jira"}
    assert (saved(tmp_path)["vcs"], saved(tmp_path)["tracker"]) == ("github", "github")


def git_repo(path, remote=None):
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    if remote:
        subprocess.run(["git", "remote", "add", "origin", remote], cwd=path, check=True)
    return path


@pytest.mark.parametrize(
    "remote, host",
    [
        ("https://github.com/me/repo.git", "github"),
        ("git@github.com:me/repo.git", "github"),
        ("https://user@bitbucket.org/me/repo.git", "bitbucket"),
        ("ssh://git@bitbucket.org:22/me/repo.git", "bitbucket"),
        ("https://gitlab.com/me/repo.git", "gitlab"),
        ("git@gitlab.mycorp.io:me/repo.git", "gitlab"),
        ("https://git.example.com/me/repo.git", None),
        (None, None),
    ],
)
def test_detect_vcs_from_the_origin_remote(tmp_path, remote, host):
    assert detect_vcs(git_repo(tmp_path, remote)) == host


def test_the_detected_host_comes_first_and_is_labelled(tmp_path):
    seen = []

    class Spy:
        def choose(self, question, options, disabled=()):
            seen.append(options)
            return "github"

    git_repo(tmp_path, "git@bitbucket.org:me/repo.git")

    screens._ask_vcs(tmp_path, Spy())

    assert seen[0] == [
        ("bitbucket", "Bitbucket (detected, coming soon)"),
        ("github", "GitHub"),
        ("gitlab", "GitLab (coming soon)"),
    ]


def test_without_a_remote_github_comes_first_and_nothing_is_detected(tmp_path):
    options = []

    class Spy:
        def choose(self, question, choices, disabled=()):
            options.extend(choices)
            return "github"

    screens._ask_vcs(git_repo(tmp_path), Spy())

    assert options[0] == ("github", "GitHub")
    assert all("(detected)" not in label for _, label in options)


def test_openai_is_the_first_provider_offered():
    """OpenAI is k0's default provider: setup offers it first."""
    assert screens._PROVIDERS[0] == ("openai", "OpenAI API")


def test_a_detected_gitlab_comes_first_but_cannot_be_picked(tmp_path):
    console = make_console()
    git_repo(tmp_path, "https://gitlab.com/me/repo.git")
    prompt = make_prompt(console, "1", "gitlab", "github", "github", "1", "1", "pytest")

    run_project_setup(tmp_path, prompt, console)

    assert (saved(tmp_path)["vcs"], saved(tmp_path)["tracker"]) == ("github", "github")


def test_trackers_are_filtered_by_the_code_host(tmp_path):
    seen = []

    class Spy:
        def choose(self, question, options, disabled=()):
            seen.append([key for key, _ in options])
            return "github"

    for host in ("github", "gitlab", "bitbucket"):
        screens._ask_tracker(host, Spy())

    assert seen == [["github", "linear", "jira"], ["gitlab", "linear", "jira"], ["jira", "linear"]]


def test_project_setup_takes_another_branch_and_command(tmp_path):
    console = make_console()
    prompt = make_prompt(console, "1", "1", "2", "", "develop", "1", "", "make check")

    path = run_project_setup(tmp_path, prompt, console)

    data = yaml.safe_load(path.read_text())
    assert data["base_branch"] == "develop"
    assert data["test_cmd"] == "make check"
    assert prompt.pending == []


def test_project_setup_without_a_test_suggestion_offers_only_another(tmp_path):
    console = make_console()

    run_project_setup(tmp_path, make_prompt(console, "1", "1", "1", "1", "pytest -x"), console)

    assert yaml.safe_load((tmp_path / ".k0-mem/config.yaml").read_text())["test_cmd"] == "pytest -x"


# --- provider setup ------------------------------------------------------------


def lister(*models):
    calls = []

    def list_models(provider, base_url):
        calls.append((provider, base_url))
        return list(models)

    list_models.calls = calls
    return list_models


def test_ollama_offers_installed_models_and_writes_the_config(tmp_path):
    home, root = tmp_path / "home", tmp_path / "repo"
    root.mkdir()
    console = make_console()
    models = lister("qwen3:8b", "llama3.1")
    # provider, custom; strong: model 2, high; middle: model 1, low; light: model 1, none
    prompt = make_prompt(console, "ollama", "custom", "2", "1", "1", "3", "1", "4")

    path = run_provider_setup(home, prompt, console, root=root, list_models=models)

    assert path == home / ".k0ntrol" / "config.yaml"
    assert models.calls[0] == ("ollama", "http://localhost:11434")
    assert len(models.calls) == 1
    data = user_config(home)
    assert "providers" not in data
    assert set(data["agents"]) == {"planner", "researcher", "implementer", "reviewer", "codebase-info"}
    assert data["agents"]["planner"] == {"provider": "ollama", "model": "llama3.1", "effort": "high"}
    assert data["agents"]["reviewer"] == data["agents"]["planner"]
    assert data["agents"]["implementer"] == {"provider": "ollama", "model": "qwen3:8b", "effort": "low"}
    assert data["agents"]["researcher"] == data["agents"]["planner"]
    assert data["agents"]["codebase-info"] == {"provider": "ollama", "model": "qwen3:8b"}
    assert data["helpers"]["bulk_read"] == data["agents"]["codebase-info"]
    assert data["helpers"]["reflect"] == data["agents"]["codebase-info"]
    out = screen(console)
    assert "Choose the models k0 uses" in out
    assert "PLANNER" in out and "llama3.1 · high" in out
    assert "check it with /status · k0 doctor --live" in out


def test_ollama_uses_the_base_url_from_the_project_config(tmp_path):
    home, root = tmp_path / "home", tmp_path / "repo"
    (root / ".k0-mem").mkdir(parents=True)
    (root / ".k0-mem/config.yaml").write_text("providers:\n  ollama:\n    base_url: http://box:1\n")
    console = make_console()
    models = lister("m")

    run_provider_setup(home, make_prompt(console, "ollama", "custom", *["1"] * 6), console,
                       root=root, list_models=models)

    assert models.calls == [("ollama", "http://box:1")]


def test_ollama_unreachable_warns_and_asks_for_model_names(tmp_path):
    home = tmp_path / "home"
    console = make_console()

    def down(provider, base_url):
        raise ConnectionError("refused")

    answers = ["ollama", "type", "qwen3:8b", "1", "qwen3:8b", "1", "", "qwen3:4b", "1"]
    path = run_provider_setup(home, make_prompt(console, *answers), console,
                              root=tmp_path, list_models=down)

    out = screen(console)
    assert "Ollama is not reachable at http://localhost:11434" in out
    assert "pull a model that can call tools" in out
    assert out.count("Start Ollama") == 1
    assert yaml.safe_load(path.read_text())["helpers"]["reflect"]["model"] == "qwen3:4b"


def test_lmstudio_is_not_offered_but_stays_loadable():
    from k0ntrol.providers import REGISTRY

    assert "lmstudio" not in [key for key, _ in screens._PROVIDERS]
    assert "lmstudio" in REGISTRY


def test_default_lister_wraps_tool_calling_models(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(screens, "tool_calling_models",
                        lambda provider, url: seen.append((provider, url)) or ["m1"])
    console = make_console()

    run_provider_setup(tmp_path / "home", make_prompt(console, "ollama", "custom", *["1"] * 6),
                       console, root=tmp_path)

    assert seen == [("ollama", "http://localhost:11434")]


def test_bedrock_presets_region_and_saved_key(tmp_path):
    home = tmp_path / "home"
    console = make_console()
    secret = fake_secret("  bearer-123 ")
    # strong: Qwen3 Next (1); middle: Qwen3 Coder Next (1); light: Nova Lite (4), no effort (1)
    answers = ["bedrock", "custom", "1", "1", "1", "1", "4", "1", "3", "save"]  # region 3: eu-west-1

    path = run_provider_setup(home, make_prompt(console, *answers), console,
                              root=tmp_path, read_secret=secret)

    data = yaml.safe_load(path.read_text())
    assert data["providers"] == {"bedrock": {"params": {"region_name": "eu-west-1"}}}
    assert data["agents"]["planner"]["model"] == "qwen.qwen3-next-80b-a3b"
    assert data["agents"]["implementer"]["model"] == "qwen.qwen3-coder-next"
    assert data["helpers"]["reflect"]["model"] == "us.amazon.nova-lite-v1:0"
    assert credentials_path(home).read_text() == "AWS_BEARER_TOKEN_BEDROCK=bearer-123\n"
    assert stat.S_IMODE(credentials_path(home).stat().st_mode) == 0o600
    assert secret.asked == ["AWS_BEARER_TOKEN_BEDROCK (hidden as you type, enter to skip): "]
    out = screen(console)
    assert "Saved AWS_BEARER_TOKEN_BEDROCK" in out
    assert "bearer-123" not in out
    assert "bearer-123" not in path.read_text()


def test_bedrock_tested_default_comes_first_per_tier():
    assert [key for key, _ in screens._bedrock_options("strong")][:2] == [
        "qwen.qwen3-next-80b-a3b", "qwen.qwen3-coder-next"]
    assert screens._bedrock_options("middle")[0] == (
        "qwen.qwen3-coder-next", "Qwen3 Coder Next (tested)")
    assert screens._bedrock_options("light")[0][0] == "qwen.qwen3-next-80b-a3b"
    keys = [key for key, _ in screens._bedrock_options("light")]
    assert len(keys) == 7 and len(set(keys)) == 7
    assert "us.anthropic.claude-haiku-5-5-v1:0" in keys


def test_bedrock_another_region_and_another_model(tmp_path):
    home = tmp_path / "home"
    console = make_console()
    answers = ["bedrock", "custom", "8", "my.model", "1", "1", "1", "1", "1", "4", "ap-south-1", "env"]

    run_provider_setup(home, make_prompt(console, *answers), console,
                       root=tmp_path, read_secret=no_secret)

    data = user_config(home)
    assert data["providers"]["bedrock"]["params"]["region_name"] == "ap-south-1"
    assert data["agents"]["planner"]["model"] == "my.model"
    assert not credentials_path(home).exists()


def test_effort_options_keep_one_order_and_tag_the_tier_default():
    seen = []

    class Spy:
        def choose(self, question, options, disabled=()):
            seen.append(options)
            return next(key for key, label in options if "(recommended)" in label)

    assert screens._ask_effort(Spy(), "strong") == "high"
    assert screens._ask_effort(Spy(), "middle") == "medium"
    assert screens._ask_effort(Spy(), "light") is None
    assert {tuple(key for key, _ in options) for options in seen} == {
        ("high", "medium", "low", "none")
    }
    assert [label for _, label in seen[1]][1] == "Medium (recommended)"


def test_choosing_no_effort_cancels_the_shipped_default(tmp_path):
    home = tmp_path / "home"
    console = make_console()
    # strong: model 1, effort "none" (4th); middle: 1, medium; light: 1, none
    answers = ["anthropic", "custom", "1", "4", "1", "2", "1", "4", "2"]

    run_provider_setup(home, make_prompt(console, *answers), console, root=tmp_path,
                       read_secret=no_secret)

    cfg = load_config(tmp_path, home_dir=home)
    assert cfg["agents"]["planner"]["effort"] is None
    assert cfg["agents"]["implementer"]["effort"] == "medium"
    assert "effort" not in cfg["agents"]["codebase-info"]
    assert "effort" not in user_config(home)["helpers"]["reflect"]


def test_anthropic_offers_its_claude_ids_tier_first(tmp_path):
    seen = []

    class Spy:
        def choose(self, question, options, disabled=()):
            seen.append((question, [key for key, _ in options]))
            return options[0][0]

    models = screens._model_options("anthropic", "light", None)
    assert [key for key, _ in models][0] == "claude-haiku-5-5"
    assert [label for _, label in models] == ["Claude Haiku 5.5", "Claude Opus 5.5", "Claude Sonnet 5.5"]
    assert screens._ask_model(Spy(), "middle", models) == "claude-haiku-5-5"
    assert seen[0][0] == "Model for IMPLEMENTER"
    assert seen[0][1][-1] == screens._OTHER
    openrouter = screens._model_options("openrouter", "strong", None)
    assert openrouter[0][0] == "anthropic/claude-opus-5.5"


def test_anthropic_saves_the_first_credential_name(tmp_path):
    home = tmp_path / "home"
    console = make_console()
    secret = fake_secret("sk-ant")
    answers = ["anthropic", "custom"] + ["1"] * 6 + ["1"]

    run_provider_setup(home, make_prompt(console, *answers), console, root=tmp_path,
                       read_secret=secret)

    assert credentials_path(home).read_text() == "ANTHROPIC_API_KEY=sk-ant\n"
    assert "ANTHROPIC_API_KEY" not in (home / ".k0ntrol" / "config.yaml").read_text().split("\n", 2)[2]


def test_an_empty_key_saves_nothing(tmp_path):
    home = tmp_path / "home"
    console = make_console()
    answers = ["openrouter", "custom"] + ["1"] * 6 + ["1"]

    run_provider_setup(home, make_prompt(console, *answers), console, root=tmp_path,
                       read_secret=fake_secret("  "))

    assert not credentials_path(home).exists()
    assert "No key entered; nothing saved." in screen(console)


def test_openai_offers_its_presets_without_a_placeholder_label():
    openai = screens._model_options("openai", "strong", None)
    assert openai == [("gpt-6.1-terra", "gpt-6.1-terra"), ("gpt-6-luna", "gpt-6-luna")]
    assert screens._model_options("openai_compatible", "light", None)
    assert screens._model_options("unknown", "light", None) == []


def test_gemini_and_vertex_share_one_model_table_recommended_first():
    gemini = screens._model_options("gemini", "strong", None)
    assert gemini == [
        ("gemini-helium", "Gemini Helium"),
        ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
        ("gemini-4-carbon", "Gemini 4 Carbon (paid tier only)"),
        ("gemini-4-neon", "Gemini 4 Neon (paid tier only)"),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ]
    assert screens._model_options("gemini", "light", None)[0][0] == "gemini-3.5-flash-lite"
    vertex = screens._model_options("vertex", "strong", None)
    assert [key for key, _ in vertex] == [key for key, _ in gemini]
    assert not [label for _, label in vertex if "paid tier" in label]


def test_gemini_quick_setup_saves_the_key_and_the_recommended_models(tmp_path):
    home = tmp_path / "home"
    console = make_console()
    secret = fake_secret("AIza-1")

    run_provider_setup(home, make_prompt(console, "gemini", "quick", "save"), console,
                       root=tmp_path, read_secret=secret)

    data = user_config(home)
    assert "providers" not in data
    assert data["agents"]["planner"] == {"provider": "gemini", "model": "gemini-helium", "effort": "high"}
    assert data["agents"]["implementer"] == {"provider": "gemini", "model": "gemini-helium", "effort": "medium"}
    assert data["agents"]["codebase-info"] == {"provider": "gemini", "model": "gemini-3.5-flash-lite"}
    assert credentials_path(home).read_text() == "GEMINI_API_KEY=AIza-1\n"


@pytest.mark.parametrize(
    "answers, location",
    [(["global"], "global"), (["2", "europe-west4"], "europe-west4")],
)
def test_vertex_saves_the_project_and_location_and_never_asks_for_a_key(
    tmp_path, answers, location
):
    home = tmp_path / "home"
    console = make_console()
    prompt = make_prompt(console, "vertex", "quick", "my-project", *answers)

    run_provider_setup(home, prompt, console, root=tmp_path, read_secret=no_secret)

    data = user_config(home)
    assert data["providers"] == {
        "vertex": {"params": {"project": "my-project", "location": location}}
    }
    assert data["agents"]["planner"]["model"] == "gemini-helium"
    assert prompt.pending == []
    assert not credentials_path(home).exists()
    assert "gcloud auth application-default login" in screen(console)


def test_mlx_offers_the_models_its_server_lists(tmp_path):
    home = tmp_path / "home"
    console = make_console()
    models = lister("mlx-community/Qwen3-8B-4bit")

    run_provider_setup(home, make_prompt(console, "mlx", "quick"), console,
                       root=tmp_path, list_models=models, read_secret=no_secret)

    assert models.calls == [("mlx", "http://localhost:8080/v1")]
    assert user_config(home)["agents"]["planner"] == {
        "provider": "mlx", "model": "mlx-community/Qwen3-8B-4bit", "effort": "high"}


def test_mlx_down_shows_its_own_start_command(tmp_path):
    console = make_console()

    def down(provider, base_url):
        raise ConnectionError("refused")

    run_provider_setup(tmp_path / "home", make_prompt(console, "mlx", "back", "anthropic", "quick", "env"),
                       console, root=tmp_path, list_models=down, read_secret=no_secret)

    out = screen(console)
    assert "MLX is not reachable at http://localhost:8080/v1" in out
    assert "mlx_lm.server --model <repo>" in out
    assert "pull a model" not in out


def test_an_empty_mlx_list_claims_nothing_about_tool_calling(tmp_path):
    console = make_console()

    run_provider_setup(tmp_path / "home", make_prompt(console, "mlx", "back", "anthropic", "quick", "env"),
                       console, root=tmp_path, list_models=lister(), read_secret=no_secret)

    out = screen(console)
    assert "MLX lists no models." in out
    assert "can call tools" not in out


def test_first_run_openai_shows_only_shipped_labels_and_one_effort_order(tmp_path):
    seen = []

    class Spy:
        def choose(self, question, options):
            seen.append((question, options))
            keys = [key for key, _ in options]
            return "openai" if "openai" in keys else "env" if "env" in keys else keys[0]

    home = tmp_path / "home"
    run_provider_setup(home, Spy(), make_console(), root=tmp_path, read_secret=no_secret)

    labels = [label for _, options in seen for _, label in options]
    assert not [
        label
        for label in labels
        if "(untested)" in label
    ]
    assert not [label for label in labels if "LM Studio" in label or "(placeholder)" in label]
    efforts = [options for question, options in seen if question.startswith("Effort")]
    assert len(efforts) == 3
    assert {tuple(key for key, _ in options) for options in efforts} == {
        ("high", "medium", "low", "none")
    }
    from k0ntrol.providers import model_kwargs

    cfg = load_config(tmp_path, home_dir=home)
    kwargs = model_kwargs(cfg, cfg["agents"]["planner"], environ={})
    assert kwargs["use_responses_api"] is True


def test_openai_runs_end_to_end_with_another_model(tmp_path):
    home = tmp_path / "home"
    console = make_console()
    answers = ["openai", "3", "gpt-x", "1", "1", "1", "1", "1", "2"]

    run_provider_setup(home, make_prompt(console, *answers), console, root=tmp_path,
                       read_secret=no_secret)

    assert user_config(home)["agents"]["planner"]["model"] == "gpt-x"


def test_a_symlinked_user_config_is_replaced_by_a_regular_file(tmp_path):
    home = tmp_path / "home"
    (home / ".k0ntrol").mkdir(parents=True)
    target = tmp_path / "dotfiles" / "k0.yaml"
    target.parent.mkdir()
    target.write_text("threshold_lines: 500\n")
    link = home / ".k0ntrol" / "config.yaml"
    link.symlink_to(target)
    console = make_console()

    run_provider_setup(home, make_prompt(console, "ollama", "custom", *["1"] * 6), console,
                       root=tmp_path, list_models=lister("m"))

    assert not link.is_symlink()
    assert target.read_text() == "threshold_lines: 500\n"
    data = yaml.safe_load(link.read_text())
    assert data["threshold_lines"] == 500
    assert data["agents"]["planner"]["model"] == "m"


def test_the_rewrite_keeps_other_settings_and_drops_old_providers(tmp_path):
    home = tmp_path / "home"
    (home / ".k0ntrol").mkdir(parents=True)
    (home / ".k0ntrol" / "config.yaml").write_text(
        "max_attempts: 3\nproviders:\n  ollama:\n    base_url: http://old:1\n"
        "agents:\n  spec: {provider: ollama, model: old}\n")
    console = make_console()

    run_provider_setup(home, make_prompt(console, "ollama", "custom", *["1"] * 6), console,
                       root=tmp_path, list_models=lister("m"))

    data = user_config(home)
    assert data["max_attempts"] == 3
    assert "providers" not in data
    assert data["agents"]["planner"]["model"] == "m"
    assert (home / ".k0ntrol" / "config.yaml").read_text().startswith("# k0 user config")


@pytest.mark.parametrize("content", ["{{ not yaml", "- a\n- b\n"])
def test_an_unreadable_user_config_is_simply_replaced(tmp_path, content):
    home = tmp_path / "home"
    (home / ".k0ntrol").mkdir(parents=True)
    (home / ".k0ntrol" / "config.yaml").write_text(content)
    console = make_console()

    run_provider_setup(home, make_prompt(console, "ollama", "custom", *["1"] * 6), console,
                       root=tmp_path, list_models=lister("m"))

    assert set(user_config(home)) == {"agents", "helpers"}


def test_no_secret_is_ever_written_to_the_config(tmp_path):
    home = tmp_path / "home"
    console = make_console()
    answers = ["bedrock", "custom"] + ["1"] * 6 + ["1", "save"]

    path = run_provider_setup(home, make_prompt(console, *answers), console, root=tmp_path,
                              read_secret=fake_secret("topsecret"))

    assert "topsecret" not in path.read_text()
    assert load_config(tmp_path, home_dir=home)["providers"]["bedrock"]["params"] == {
        "region_name": "us-east-1"}


# --- the quick path: recommended models in one answer ---------------------------


def test_recommended_models_take_one_answer_for_a_hosted_provider(tmp_path):
    home = tmp_path / "home"
    console = make_console()

    run_provider_setup(home, make_prompt(console, "anthropic", "quick", "env"), console,
                       root=tmp_path, read_secret=no_secret)

    data = user_config(home)
    assert data["agents"]["planner"] == {"provider": "anthropic", "model": "claude-opus-5-5", "effort": "high"}
    assert data["agents"]["implementer"] == {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "medium"}
    assert data["agents"]["codebase-info"] == {"provider": "anthropic", "model": "claude-haiku-5-5"}
    assert screens._HOW in screen(console)
    picks = screens._recommended("anthropic", None)
    assert screens._quick_label(picks) == "Recommended: Claude Opus 5.5 · Claude Sonnet 5.5 · Claude Haiku 5.5"


def test_bedrock_recommends_its_tested_models(tmp_path):
    home = tmp_path / "home"
    console = make_console()

    run_provider_setup(home, make_prompt(console, "bedrock", "quick", "1", "env"), console,
                       root=tmp_path, read_secret=no_secret)

    data = user_config(home)
    assert data["agents"]["planner"]["model"] == "qwen.qwen3-next-80b-a3b"
    assert data["agents"]["implementer"]["model"] == "qwen.qwen3-coder-next"
    assert data["providers"]["bedrock"]["params"]["region_name"] == "us-east-1"


def test_a_local_provider_offers_one_installed_model_for_every_agent(tmp_path):
    home = tmp_path / "home"
    console = make_console()

    run_provider_setup(home, make_prompt(console, "ollama", "quick"), console,
                       root=tmp_path, list_models=lister("qwen3:8b", "llama3.1"))

    data = user_config(home)
    assert {entry["model"] for entry in data["agents"].values()} == {"qwen3:8b"}
    assert screens._quick_label(screens._recommended("ollama", ["qwen3:8b"])) == "Use qwen3:8b for every agent"


def test_placeholder_models_are_never_recommended(tmp_path):
    seen = []

    class Spy:
        def choose(self, question, options, disabled=()):
            seen.append(question)
            return options[0][0]

    assert screens._ask_tiers(Spy(), "openai", None)["strong"]["model"] == "gpt-6.1-terra"
    assert screens._HOW not in seen



def test_a_local_provider_that_is_down_lets_you_choose_another(tmp_path):
    home = tmp_path / "home"
    console = make_console()

    def down(provider, base_url):
        raise ConnectionError("refused")

    answers = ["ollama", "back", "anthropic", "quick", "env"]
    run_provider_setup(home, make_prompt(console, *answers), console, root=tmp_path,
                       list_models=down, read_secret=no_secret)

    assert user_config(home)["agents"]["planner"]["provider"] == "anthropic"
    assert "<urlopen" not in screen(console)


# --- terminal background --------------------------------------------------------


def background_options(environ):
    seen = []

    class Spy:
        def choose(self, question, options, disabled=()):
            seen.append((question, options))
            return options[0][0]

    chosen = screens.ask_background(Spy(), environ)
    return chosen, seen[0]


def test_setup_preselects_light_when_colorfgbg_says_so():
    chosen, (question, options) = background_options({"COLORFGBG": "0;15"})
    assert "background" in question
    assert chosen == "light"
    assert {key for key, _ in options} == {"dark", "light"}


def test_setup_preselects_dark_when_colorfgbg_is_unset():
    chosen, _ = background_options({})
    assert chosen == "dark"


def test_the_background_answer_is_saved_beside_the_models(tmp_path):
    home = tmp_path / "home"
    screens.save_background(home, "light")
    path = run_provider_setup(
        home, make_prompt(make_console(), "ollama", "custom", *["1"] * 6), make_console(),
        root=tmp_path, list_models=lambda *_: ["m"],
    )
    config = yaml.safe_load(path.read_text())
    assert config["ui"] == {"theme": "light"}
    assert config["agents"]
    assert load_config(tmp_path, home_dir=home)["ui"]["theme"] == "light"


@pytest.mark.parametrize(
    "pyproject",
    [
        '[project]\ndependencies = ["pytest-cov"]\n',
        "[tool.pytest.ini_options]\naddopts = '-q'\n",
        '[project]\ndependencies = ["pytest-cov"]\n[tool.pytest.ini_options]\n',
        "[project\n",
    ],
)
def test_only_a_declared_pytest_requirement_counts(tmp_path, pyproject):
    (tmp_path / "pyproject.toml").write_text(pyproject)

    assert suggest_test_command(tmp_path) is None


def test_a_lockfile_package_other_than_pytest_does_not_count(tmp_path):
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "pytest-cov"\n')

    assert suggest_test_command(tmp_path) is None
