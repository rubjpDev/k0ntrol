"""Setup screens: the project once per repo, the provider once per machine.

Both are Claude Code-style questions over :class:`Prompt`. The project screen
asks where the code is hosted, which issue tracker fits that host, the base
branch and the test command, and writes ``.k0-mem/config.yaml``. The provider
screen rewrites the one user config, ``~/.k0ntrol/config.yaml``. Both run
again from ``/config``.
"""

import getpass
import os
import re
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path

import yaml
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from k0ntrol.config import AGENTS, HELPERS, VCS_TRACKERS, load_config
from k0ntrol.credentials import save_credential
from k0ntrol.frontends.prompt import Prompt
from k0ntrol.frontends import theme
from k0ntrol.frontends.theme import BULLET, background_from_env
from k0ntrol.init_flow import (
    _CLAUDE_TIER_MODELS,
    _GEMINI_TIER_MODELS,
    _TIER_EFFORT,
    _TIER_MODELS,
    _TIER_ROSTER,
    _provider_base_url,
    _tier_of,
)
from k0ntrol.memory.layout import PROJECT_CONFIG_HEAD, init_project
from k0ntrol.providers import MLX_START, REGISTRY, VERTEX_LOGIN, tool_calling_models
from k0ntrol.workflow.change import default_base_branch, origin_url

_OTHER = "other…"
_USER_CONFIG_HEAD = (
    "# k0 user config: provider and model choices (written by the setup screen).\n"
    "# Never put API keys here; k0 keeps them in ~/.k0ntrol/credentials.\n"
)

# --- project setup ------------------------------------------------------------

_VCS_HOSTS = {"github": "GitHub", "gitlab": "GitLab", "bitbucket": "Bitbucket"}
_TRACKER_NAMES = {
    "github": "GitHub Issues",
    "gitlab": "GitLab Issues",
    "linear": "Linear",
    "jira": "Jira",
}
# Saved as given; the tracker commands need GitHub code + GitHub Issues in 0.1.0.
_UNSHIPPED = "  coming soon: #<issue> runs need GitHub in 0.1.0; chat and /implement <task> still work here"
_HOST_PATTERN = re.compile(r"^(?:\w+://)?(?:[^@/]+@)?([^/:]+)")
_TEST_COMMANDS = (
    ("package.json", "npm test"),
    ("go.mod", "go test ./..."),
    ("Cargo.toml", "cargo test"),
)


def run_project_setup(root: Path, prompt: Prompt, console: Console) -> Path:
    """Ask code host, tracker, base branch and test command; write the config."""
    _print_title(
        console,
        f"Set up k0 for {root.name}",
        "Saved in .k0-mem/config.yaml; you can change it later.",
    )
    vcs = _ask_vcs(root, prompt)
    tracker = _ask_tracker(vcs, prompt)
    if vcs != "github" or tracker != "github":
        console.print(Text(_UNSHIPPED, style=theme.WARN))
    answers = {
        "vcs": vcs,
        "tracker": tracker,
        "base_branch": _ask_base_branch(root, prompt),
        "test_cmd": _ask_test_cmd(root, prompt),
    }
    init_project(root)
    path = root / ".k0-mem" / "config.yaml"
    path.write_text(
        PROJECT_CONFIG_HEAD + yaml.safe_dump(answers, sort_keys=False), encoding="utf-8"
    )
    _print_ok(console, f"Saved {path.relative_to(root).as_posix()}")
    return path


def suggest_test_command(root: Path) -> str | None:
    pytest_command = _pytest_command(root)
    if pytest_command:
        return pytest_command
    return next((cmd for name, cmd in _TEST_COMMANDS if (root / name).exists()), None)


def _pytest_command(root: Path) -> str | None:
    """A pytest command only when pyproject.toml or uv.lock names pytest;
    a static read, the command never runs during setup."""
    if _names_pytest(root / "uv.lock"):
        return "uv run pytest -q"
    return "pytest -q" if _names_pytest(root / "pyproject.toml") else None


def _names_pytest(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8")
        if path.name == "uv.lock":
            return re.search(r'^name = "pytest"$', text, re.MULTILINE) is not None
        return _declares_pytest(tomllib.loads(text))
    except (OSError, tomllib.TOMLDecodeError):
        return False


def _declares_pytest(data: dict) -> bool:
    project = data.get("project", {})
    groups = [
        project.get("dependencies", []),
        *project.get("optional-dependencies", {}).values(),
        *data.get("dependency-groups", {}).values(),
    ]
    return any(_requirement_name(item) == "pytest" for group in groups for item in group)


def _requirement_name(item: object) -> str:
    match = re.match(r"[A-Za-z0-9._-]+", item) if isinstance(item, str) else None
    return match.group(0).lower().replace("_", "-") if match else ""


def detect_vcs(root: Path) -> str | None:
    """The code host named by the ``origin`` remote, if it is a known one."""
    match = _HOST_PATTERN.match(origin_url(root))
    host = match.group(1).lower() if match else ""
    if host == "github.com":
        return "github"
    if host == "bitbucket.org":
        return "bitbucket"
    return "gitlab" if "gitlab" in host else None


def _ask_vcs(root: Path, prompt: Prompt) -> str:
    detected = detect_vcs(root)
    hosts = sorted(_VCS_HOSTS, key=lambda host: host != detected)
    options = [(host, _host_label(host, detected)) for host in hosts]
    coming = {host for host in hosts if host != "github"}
    return prompt.choose("Where is this repo's code hosted?", options, disabled=coming)


def _host_label(host: str, detected: str | None) -> str:
    tags = ["detected"] if host == detected else []
    tags += [] if host == "github" else ["coming soon"]
    return f"{_VCS_HOSTS[host]} ({', '.join(tags)})" if tags else _VCS_HOSTS[host]


def _ask_tracker(vcs: str, prompt: Prompt) -> str:
    options = [(name, _tracker_label(name)) for name in VCS_TRACKERS[vcs]]
    coming = {name for name in VCS_TRACKERS[vcs] if name != "github"}
    return prompt.choose("Which issue tracker does this repo use?", options, disabled=coming)


def _tracker_label(name: str) -> str:
    label = _TRACKER_NAMES[name]
    return label if name == "github" else f"{label} (coming soon)"


def _ask_base_branch(root: Path, prompt: Prompt) -> str:
    detected = default_base_branch(root)
    options = [(detected, f"{detected} (detected)"), (_OTHER, "Another branch…")]
    choice = prompt.choose("Which branch do pull requests target?", options)
    return _ask_nonempty(prompt, "base branch") if choice == _OTHER else choice


def _ask_test_cmd(root: Path, prompt: Prompt) -> str:
    suggestion = suggest_test_command(root)
    options = [(suggestion, suggestion)] if suggestion else []
    options.append((_OTHER, "Another command…"))
    choice = prompt.choose("How do you run this repo's tests?", options)
    return _ask_nonempty(prompt, "test command") if choice == _OTHER else choice


def _ask_nonempty(prompt: Prompt, label: str) -> str:
    while True:
        answer = prompt.ask_text(label).strip()
        if answer:
            return answer


# --- provider setup -----------------------------------------------------------

_PROVIDERS = [
    ("openai", "OpenAI API"),
    ("anthropic", "Anthropic API"),
    ("bedrock", "Amazon Bedrock"),
    ("gemini", "Google Gemini API (AI Studio key)"),
    ("ollama", "Ollama (local)"),
    ("mlx", "MLX (local, Apple silicon)"),
    ("openrouter", "OpenRouter"),
    ("vertex", "Google Vertex"),
]
_LOCAL_NAMES = {"ollama": "Ollama", "lmstudio": "LM Studio", "mlx": "MLX"}
_TIER_QUESTION = {
    "strong": "PLANNER, RESEARCHER and REVIEWER",
    "middle": "IMPLEMENTER",
    "light": "CODEBASE-INFO and helpers",
}
_CLAUDE_NAMES = {"strong": "Opus", "middle": "Sonnet", "light": "Haiku"}
_BEDROCK_TESTED = {
    "strong": "qwen.qwen3-next-80b-a3b",
    "middle": "qwen.qwen3-coder-next",
    "light": "qwen.qwen3-next-80b-a3b",
}
_BEDROCK_PRESETS = [
    ("qwen.qwen3-next-80b-a3b", "Qwen3 Next 80B (tested)"),
    ("qwen.qwen3-coder-next", "Qwen3 Coder Next (tested)"),
    ("us.amazon.nova-pro-v1:0", "Amazon Nova Pro"),
    ("us.amazon.nova-lite-v1:0", "Amazon Nova Lite"),
]
_GEMINI_PRESETS = [
    ("gemini-helium", "Gemini Helium"),
    ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
    ("gemini-4-carbon", "Gemini 4 Carbon"),
    ("gemini-4-neon", "Gemini 4 Neon"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
]
_GEMINI_PAID_ONLY = ("gemini-4-carbon", "gemini-4-neon")
_PLACEHOLDERS = {
    "openai": ["gpt-6.1-terra", "gpt-6-luna"],
    "openai_compatible": ["gpt-6.1-terra", "gpt-6-luna"],
}
_EFFORTS = [
    ("high", "High"),
    ("medium", "Medium"),
    ("low", "Low"),
    ("none", "Provider default (no effort)"),
]
_REGIONS = [("us-east-1", "us-east-1"), ("us-west-2", "us-west-2"), ("eu-west-1", "eu-west-1")]
_LOCATIONS = [("global", "global"), (_OTHER, "Another location…")]
_KEY_CHOICES = [
    ("save", "Save an API key for k0 (stored in ~/.k0ntrol/credentials, readable only by you)"),
    ("env", "I set it myself (environment or credential chain)"),
]
_BEDROCK_KEY = "AWS_BEARER_TOKEN_BEDROCK"
_ROSTER_KINDS = ("providers", "agents", "helpers")


def run_provider_setup(
    home: Path,
    prompt: Prompt,
    console: Console,
    *,
    root: Path,
    list_models: Callable[[str, str], list[str]] | None = None,
    read_secret: Callable[[str], str] = getpass.getpass,
) -> Path:
    """Pick a provider, a model and an effort per tier; write the user config."""
    _print_title(
        console,
        "Choose the models k0 uses",
        "Saved in ~/.k0ntrol/config.yaml; run /config to change it later.",
    )
    provider, installed = _ask_provider(prompt, console, root, list_models or _default_lister)
    tiers = _ask_tiers(prompt, provider, installed)
    settings = _ask_provider_settings(prompt, provider)
    _ask_credential(home, prompt, console, provider, read_secret)
    config = _build_config(provider, tiers, settings)
    path = _write_user_config(home, config)
    load_config(root, home_dir=home)
    _print_summary(console, config)
    return path


_BACKGROUNDS = {"dark": "Dark", "light": "Light"}


def ask_background(
    prompt: Prompt, environ: Mapping[str, str] = os.environ
) -> str:
    """The terminal's background, ``COLORFGBG``'s guess first (so preselected)."""
    guess = background_from_env(environ)
    options = [(guess, f"{_BACKGROUNDS[guess]} (detected)" if "COLORFGBG" in environ else _BACKGROUNDS[guess])]
    options += [(key, label) for key, label in _BACKGROUNDS.items() if key != guess]
    return prompt.choose("Terminal background?", options)


def save_background(home: Path, name: str) -> Path:
    """Write ``ui.theme`` to the user config; other settings stay."""
    return _write_user_config(home, {"ui": {"theme": name}})


_NO_LOCAL_MODELS = [
    ("back", "Choose another provider"),
    ("type", "Type model names anyway"),
]


def _ask_provider(
    prompt: Prompt, console: Console, root: Path, lister: Callable[[str, str], list[str]]
) -> tuple[str, list[str] | None]:
    """The provider, plus its installed models when it runs locally. A local
    server with nothing usable offers the way back to the provider list."""
    while True:
        provider = prompt.choose("Which provider runs your models?", _PROVIDERS)
        installed = _installed_models(provider, root, console, lister)
        if installed != [] or prompt.choose("What now?", _NO_LOCAL_MODELS) == "type":
            return provider, installed


def _default_lister(provider: str, base_url: str) -> list[str]:
    return tool_calling_models(provider, base_url)


def _installed_models(
    provider: str, root: Path, console: Console, lister: Callable[[str, str], list[str]]
) -> list[str] | None:
    """The models a local provider offers; None for the others. MLX's list
    says nothing about tool calling."""
    if provider not in _LOCAL_NAMES:
        return None
    name, base_url = _LOCAL_NAMES[provider], _provider_base_url(root, provider)
    try:
        models = list(lister(provider, base_url))
        problem = (f"{name} lists no models." if provider == "mlx"
                   else f"{name} has no installed model that can call tools.")
    except Exception:
        models, problem = [], f"{name} is not reachable at {base_url}."
    if not models:
        console.print(Text(f"  {problem}", style=theme.WARN))
        console.print(Text(f"  {_start_hint(provider)}", style=theme.DIM))
    return models


def _start_hint(provider: str) -> str:
    if provider == "mlx":
        return f"Start it with: {MLX_START}"
    return f"Start {_LOCAL_NAMES[provider]} and pull a model that can call tools."


_HOW = "How should k0 pick the models?"
_CUSTOM = ("custom", "Choose a model and effort for each tier")


def _ask_tiers(prompt: Prompt, provider: str, installed: list[str] | None) -> dict:
    """The recommended models in one answer when there are real ones to
    recommend; otherwise, or on request, a model and effort per tier."""
    picks = _recommended(provider, installed)
    if picks and prompt.choose(_HOW, [("quick", _quick_label(picks)), _CUSTOM]) == "quick":
        return {tier: {"model": key, "effort": _TIER_EFFORT.get(tier)} for tier, (key, _) in picks.items()}
    return {tier: _ask_tier(prompt, provider, tier, installed) for tier in _TIER_ROSTER}


def _recommended(provider: str, installed: list[str] | None) -> dict[str, tuple[str, str]]:
    """Each tier's first model option, when the options are real models:
    installed locally, Bedrock's tested ones, Claude's or Gemini's. Never
    placeholders."""
    real = bool(installed) or provider in _TIER_MODELS
    if not real:
        return {}
    return {tier: _model_options(provider, tier, installed)[0] for tier in _TIER_ROSTER}


def _quick_label(picks: dict[str, tuple[str, str]]) -> str:
    labels = [label for _, label in picks.values()]
    if len(set(labels)) == 1:
        return f"Use {labels[0]} for every agent"
    return "Recommended: " + " · ".join(labels)


def _ask_tier(prompt: Prompt, provider: str, tier: str, installed: list[str] | None) -> dict:
    model = _ask_model(prompt, tier, _model_options(provider, tier, installed))
    return {"model": model, "effort": _ask_effort(prompt, tier)}


def _model_options(
    provider: str, tier: str, installed: list[str] | None
) -> list[tuple[str, str]]:
    if installed is not None:
        return [(model, model) for model in installed]
    if provider == "bedrock":
        return _bedrock_options(tier)
    if provider in _TIER_MODELS:
        claude = provider in _CLAUDE_TIER_MODELS
        return (_claude_options if claude else _gemini_options)(provider, tier)
    return [(m, m) for m in _PLACEHOLDERS.get(provider, [])]


def _claude_options(provider: str, tier: str) -> list[tuple[str, str]]:
    tiers = [tier, *(other for other in _TIER_ROSTER if other != tier)]
    return [
        (_CLAUDE_TIER_MODELS[provider][name], f"Claude {_CLAUDE_NAMES[name]} 5.5")
        for name in tiers
    ]


def _bedrock_options(tier: str) -> list[tuple[str, str]]:
    presets = _BEDROCK_PRESETS + _claude_options("bedrock", tier)
    tested = [preset for preset in presets if preset[0] == _BEDROCK_TESTED[tier]]
    return tested + [preset for preset in presets if preset not in tested]


def _gemini_options(provider: str, tier: str) -> list[tuple[str, str]]:
    """The tier's recommended model first. The paid tier is a Gemini API
    notion: every Vertex call is billed."""
    paid = _GEMINI_PAID_ONLY if provider == "gemini" else ()
    options = [
        (key, f"{label} (paid tier only)" if key in paid else label)
        for key, label in _GEMINI_PRESETS
    ]
    return sorted(options, key=lambda option: option[0] != _GEMINI_TIER_MODELS[tier])


def _ask_model(prompt: Prompt, tier: str, options: list[tuple[str, str]]) -> str:
    if not options:
        return _ask_nonempty(prompt, "model id")
    question = f"Model for {_TIER_QUESTION[tier]}"
    choice = prompt.choose(question, [*options, (_OTHER, "Another model…")])
    return _ask_nonempty(prompt, "model id") if choice == _OTHER else choice


def _ask_effort(prompt: Prompt, tier: str) -> str | None:
    default = _TIER_EFFORT.get(tier, "none")
    options = [
        (key, f"{label} (recommended)" if key == default else label)
        for key, label in _EFFORTS
    ]
    choice = prompt.choose(f"Effort for {_TIER_QUESTION[tier]}", options)
    return None if choice == "none" else choice


def _ask_provider_settings(prompt: Prompt, provider: str) -> dict:
    if provider == "vertex":
        return {provider: {"params": _ask_vertex_params(prompt)}}
    if provider != "bedrock":
        return {}
    choice = prompt.choose("AWS region for Bedrock", [*_REGIONS, (_OTHER, "Another region…")])
    region = _ask_nonempty(prompt, "region") if choice == _OTHER else choice
    return {provider: {"params": {"region_name": region}}}


def _ask_vertex_params(prompt: Prompt) -> dict:
    project = _ask_nonempty(prompt, "Google Cloud project id")
    choice = prompt.choose("Location for Vertex", _LOCATIONS)
    location = _ask_nonempty(prompt, "location") if choice == _OTHER else choice
    return {"project": project, "location": location}


def _ask_credential(
    home: Path,
    prompt: Prompt,
    console: Console,
    provider: str,
    read_secret: Callable[[str], str],
) -> None:
    if provider == "vertex":  # Application Default Credentials, never a key
        console.print(Text(f"  Vertex uses your Google Cloud login: {VERTEX_LOGIN}", style=theme.DIM))
        return
    names = REGISTRY[provider].credentials
    if not names or prompt.choose("API key", _KEY_CHOICES) != "save":
        return
    name = _BEDROCK_KEY if provider == "bedrock" else names[0]
    value = read_secret(f"{name} (hidden as you type, enter to skip): ").strip()
    if not value:
        console.print(Text("  No key entered; nothing saved.", style=theme.WARN))
        return
    save_credential(home, name, value)
    _print_ok(console, f"Saved {name} to ~/.k0ntrol/credentials")


def _build_config(provider: str, tiers: dict, settings: dict) -> dict:
    config: dict = {"providers": settings} if settings else {}
    config["agents"] = {name: _entry(provider, name, tiers) for name in AGENTS}
    config["helpers"] = {name: _entry(provider, name, tiers) for name in HELPERS}
    return config


def _entry(provider: str, name: str, tiers: dict) -> dict:
    tier = _tier_of(name)
    chosen = tiers[tier]
    entry = {"provider": provider, "model": chosen["model"]}
    if chosen["effort"]:
        entry["effort"] = chosen["effort"]
    elif tier in _TIER_EFFORT:
        entry["effort"] = None  # cancel the shipped default effort
    return entry


def _write_user_config(home: Path, config: dict) -> Path:
    path = home / ".k0ntrol" / "config.yaml"
    kept = _kept_settings(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    text = yaml.safe_dump({**kept, **config}, sort_keys=False)
    path.write_text(_USER_CONFIG_HEAD + text, encoding="utf-8")
    return path


def _kept_settings(path: Path) -> dict:
    """Other settings already in the user config survive the rewrite."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: value for key, value in data.items() if key not in _ROSTER_KINDS}


# --- output -------------------------------------------------------------------


def _print_title(console: Console, title: str, hint: str) -> None:
    body = Group(Text(title, style="bold"), Text(hint, style=theme.DIM))
    console.print(Panel(body, box=box.ROUNDED, border_style=theme.BORDER, expand=False))


def _print_ok(console: Console, message: str) -> None:
    console.print(Text(f"{BULLET} {message}", style=theme.OK))


def _print_summary(console: Console, config: dict) -> None:
    table = Table(box=None, show_header=False, padding=(0, 2))
    for name, entry in _summary_entries(config):
        effort = entry.get("effort")
        model = f"{entry['model']} · {effort}" if effort else entry["model"]
        table.add_row(Text(name, style=theme.DIM), model)
    _print_ok(console, "Saved ~/.k0ntrol/config.yaml")
    console.print(table)
    console.print(Text("  check it with /status · k0 doctor --live", style=theme.DIM))


def _summary_entries(config: dict) -> list[tuple[str, dict]]:
    agents = [(name.upper(), config["agents"][name]) for name in AGENTS]
    return agents + [(name, config["helpers"][name]) for name in HELPERS]


def _short(error: Exception) -> str:
    return (str(error) or type(error).__name__)[:120]
