"""The provider registry: one config entry to one chat model.

Each ``agents:``/``helpers:`` entry names a k0 provider from ``REGISTRY``;
``build_chat_model`` maps it onto ``init_chat_model`` with the registry
defaults (per the provider research and ADR 0004): LM Studio is OpenAI on
``localhost:1234``, MLX is OpenAI on ``localhost:8080``, Gemini and Vertex are
``google_genai`` with ``vertexai`` off and on, Bedrock is ``bedrock_converse``,
and Ollama gets a 64k ``num_ctx``. An entry's
``params`` override its provider's (``config.resolved_params``); secrets live
in vendor env vars and credential chains, never in config.

k0 sets no ``temperature`` and no forced ``tool_choice`` anywhere, and passes
``effort`` only when the built model's ``profile`` lists the level.
"""

import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from k0ntrol.config import resolved_params
from k0ntrol.search import (
    NATIVE_SEARCH_AGENTS,
    SEARCH_PROVIDERS,
    SearchProvider,
    native_search_provider,
    search_provider_name,
    uses_native_search,
)

OLLAMA_BASE_URL = "http://localhost:11434"
LMSTUDIO_BASE_URL = "http://localhost:1234/v1"
MLX_BASE_URL = "http://localhost:8080/v1"
OLLAMA_MIN_NUM_CTX = 65536
# mlx_lm.server cuts replies at 512 tokens unless told otherwise. A cap, not
# a reservation; ``params.max_tokens`` overrides it.
MLX_MAX_TOKENS = 16384
MLX_START = "mlx_lm.server --model <repo>"


class ProviderError(Exception):
    """Raised when a config entry cannot name one provider: it is not in the
    registry, or the environment would send its calls to another one."""


@dataclass(frozen=True)
class ProviderSpec:
    """How one k0 provider name maps onto ``init_chat_model``."""

    name: str
    model_provider: str  # init_chat_model's model_provider
    extra: str  # pip extra that installs the partner package
    module: str  # importable module that proves the extra is installed
    credentials: tuple[str, ...] = ()  # env var names; any one set counts
    credentials_required: bool = False  # missing is an error, else a warning
    defaults: Mapping[str, Any] = field(default_factory=dict)
    api_key_env: str | None = None  # env var forwarded as the api_key kwarg


REGISTRY: dict[str, ProviderSpec] = {
    spec.name: spec
    for spec in (
        ProviderSpec("ollama", "ollama", "ollama", "langchain_ollama",
                     defaults={"num_ctx": OLLAMA_MIN_NUM_CTX}),
        ProviderSpec("lmstudio", "openai", "openai", "langchain_openai",
                     credentials=("LM_STUDIO_API_KEY",),
                     defaults={"base_url": LMSTUDIO_BASE_URL,
                               "api_key": "lm-studio",
                               "stream_usage": True,
                               "metadata": {"ls_provider": "lmstudio"}},
                     api_key_env="LM_STUDIO_API_KEY"),
        ProviderSpec("mlx", "openai", "openai", "langchain_openai",
                     defaults={"base_url": MLX_BASE_URL,
                               "api_key": "mlx",
                               "stream_usage": True,
                               "max_tokens": MLX_MAX_TOKENS,
                               "metadata": {"ls_provider": "mlx"}}),
        ProviderSpec("openai", "openai", "openai", "langchain_openai",
                     credentials=("OPENAI_API_KEY",),
                     credentials_required=True,
                     defaults={"use_responses_api": True}),
        ProviderSpec("openai_compatible", "openai", "openai", "langchain_openai",
                     credentials=("OPENAI_COMPATIBLE_API_KEY",),
                     api_key_env="OPENAI_COMPATIBLE_API_KEY"),
        ProviderSpec("anthropic", "anthropic", "anthropic", "langchain_anthropic",
                     credentials=("ANTHROPIC_API_KEY",),
                     credentials_required=True),
        ProviderSpec("openrouter", "openrouter", "openrouter", "langchain_openrouter",
                     credentials=("OPENROUTER_API_KEY",),
                     credentials_required=True),
        ProviderSpec("bedrock", "bedrock_converse", "aws", "langchain_aws",
                     credentials=("AWS_ACCESS_KEY_ID", "AWS_BEARER_TOKEN_BEDROCK",
                                  "AWS_PROFILE", "AWS_DEFAULT_PROFILE")),
        ProviderSpec("gemini", "google_genai", "google", "langchain_google_genai",
                     credentials=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                     credentials_required=True,
                     defaults={"vertexai": False},
                     api_key_env="GEMINI_API_KEY"),
        ProviderSpec("vertex", "google_genai", "google", "langchain_google_genai",
                     credentials=("GOOGLE_APPLICATION_CREDENTIALS",
                                  "GOOGLE_GENAI_USE_VERTEXAI",
                                  "GOOGLE_CLOUD_PROJECT"),
                     defaults={"vertexai": True}),
    )
}

# Providers checked through a local server or an unverifiable base URL; for
# these ``model.profile.tool_calling`` is skipped in favour of server probes.
_LOCAL_PROVIDERS = frozenset({"ollama", "lmstudio", "mlx", "openai_compatible"})


def provider_spec(name: str) -> ProviderSpec:
    """The registry entry for ``name`` or a ``ProviderError`` naming it."""
    try:
        return REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY))
        raise ProviderError(f"unknown provider {name!r}; expected one of: {known}") from None


def model_kwargs(cfg: dict, entry: dict, environ: Mapping[str, str] | None = None) -> dict:
    """The init kwargs for one entry: registry defaults, then config params."""
    spec = provider_spec(entry["provider"])
    provider_cfg = (cfg.get("providers") or {}).get(entry["provider"]) or {}
    kwargs = dict(spec.defaults)
    if provider_cfg.get("base_url"):
        kwargs["base_url"] = provider_cfg["base_url"]
    kwargs.update(resolved_params(cfg, entry))
    api_key = _api_key_from_env(spec, environ)
    if api_key is not None:
        kwargs["api_key"] = api_key
    return kwargs


def build_chat_model(cfg: dict, entry: dict, *,
                     init=init_chat_model,
                     environ: Mapping[str, str] | None = None):
    """Build the chat model one ``agents:``/``helpers:`` entry names.

    ``effort`` is passed with the provider's own setting only when the built
    model's ``profile`` lists the level; otherwise it is dropped (doctor warns).
    """
    spec = provider_spec(entry["provider"])
    kwargs = model_kwargs(cfg, entry, environ=environ)
    _refuse_ambiguous_google(spec.name, kwargs, os.environ if environ is None else environ)
    model = init(entry["model"], model_provider=spec.model_provider, **kwargs)
    effort = entry.get("effort")
    if effort and supports_effort(getattr(model, "profile", None), effort):
        kwargs.update(_effort_kwargs(entry["provider"], effort))
        model = init(entry["model"], model_provider=spec.model_provider, **kwargs)
    return model


def _refuse_ambiguous_google(
    provider: str, kwargs: Mapping[str, Any], environ: Mapping[str, str]
) -> None:
    """Refuse an environment that makes the Google SDK swap Gemini and Vertex.

    ``GOOGLE_GENAI_USE_VERTEXAI`` beats ``vertexai=False``, and without a
    project ``vertexai=True`` falls back to a Gemini API key (#242).
    """
    if provider == "gemini" and _is_on(environ.get("GOOGLE_GENAI_USE_VERTEXAI")):
        raise ProviderError(
            "GOOGLE_GENAI_USE_VERTEXAI sends Gemini calls to Vertex; "
            "unset GOOGLE_GENAI_USE_VERTEXAI or use the 'vertex' provider"
        )
    if provider == "vertex" and _keyed_without_project(kwargs, environ):
        raise ProviderError(
            "a Gemini API key is set but no Google Cloud project, so Vertex calls "
            "would use that key; set providers.vertex.params.project "
            "or GOOGLE_CLOUD_PROJECT"
        )


def _is_on(value: str | None) -> bool:
    return (value or "").lower() in ("true", "1", "yes")


def _keyed_without_project(kwargs: Mapping[str, Any], environ: Mapping[str, str]) -> bool:
    keyed = any(environ.get(name) for name in REGISTRY["gemini"].credentials)
    return keyed and not (kwargs.get("project") or environ.get("GOOGLE_CLOUD_PROJECT"))


def supports_effort(profile: Mapping | None, level: str) -> bool:
    """True when ``model.profile`` lists the configured effort level."""
    levels = (profile or {}).get("reasoning_effort_levels") or ()
    return level in levels


def dropped_effort(entry: dict, profile: Mapping | None) -> str | None:
    """The configured effort level the model ignores, or ``None``."""
    effort = entry.get("effort")
    if effort and not supports_effort(profile, effort):
        return effort
    return None


def _effort_kwargs(provider: str, level: str) -> dict:
    """The per-provider setting table from the provider-config decision (#14)."""
    if provider == "anthropic":
        return {"effort": level}
    if provider == "openrouter":
        return {"reasoning": {"effort": level}}
    if provider in ("gemini", "vertex"):
        return {"thinking_level": level}
    if provider == "ollama":
        return {"reasoning": level}
    return {"reasoning_effort": level}


def roster_entries(cfg: dict, names=None) -> dict[str, dict]:
    """``{"agents.coder": entry, ...}`` for the roster a run uses.

    ``names`` is an iterable of ``"<kind>.<name>"`` labels; ``None`` selects
    every configured agent and helper.
    """
    wanted = set(names) if names is not None else None
    entries = {}
    for kind in ("agents", "helpers"):
        entries.update(_roster_kind(cfg, kind, wanted))
    return entries


def _roster_kind(cfg: dict, kind: str, wanted: set | None) -> dict[str, dict]:
    return {
        f"{kind}.{name}": entry
        for name, entry in (cfg.get(kind) or {}).items()
        if wanted is None or f"{kind}.{name}" in wanted
    }


def _api_key_from_env(spec: ProviderSpec, environ: Mapping[str, str] | None) -> str | None:
    if spec.api_key_env is None:
        return None
    env = os.environ if environ is None else environ
    return env.get(spec.api_key_env)


# --------------------------------------------------------------------------
# k0 doctor
#
# Free checks spend no tokens: config validity, extras, credential *names*
# (never values), `gh auth status` and the git remote, local-server
# reachability and tool capability, `model.profile.tool_calling`, Ollama
# `num_ctx` >= 64k and dropped effort. `free_checks` accepts `names` so a run
# can gate start on only the agents and helpers it uses, and `services` so a
# command path gates on only the non-model services it can use (#179):
# "github" is `gh auth status` plus the `origin` remote, "search" the
# configured search provider's credential.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """One doctor result; ``status`` is ``ok``, ``warning`` or ``error``."""

    name: str
    status: str
    detail: str


def has_errors(checks: Iterable[Check]) -> bool:
    """True when any check failed; warnings never block."""
    return any(c.status == "error" for c in checks)


def error_lines(checks: Iterable[Check]) -> list[str]:
    """Only the failed checks, one line each: what a refused run shows."""
    return [f"{c.status}: {c.name}: {c.detail}" for c in checks if c.status == "error"]


def report_lines(checks: Iterable[Check]) -> list[str]:
    """Human-readable doctor output: one line per check plus the notices."""
    lines = [f"{c.status}: {c.name}: {c.detail}" for c in checks]
    lines.append("note: agent-written code runs unsandboxed as your user")
    lines.append("note: when Langfuse tracing is enabled, it receives source code")
    return lines


# The non-model services a command path can ask the doctor to gate on
# (#179). ``k0 doctor`` checks them all; ``None`` means the same.
ALL_SERVICES = frozenset({"github", "search"})


def free_checks(
    cfg: dict,
    *,
    names: Iterable[str] | None = None,
    root: Path | None = None,
    services: Iterable[str] | None = None,
    init: Callable = init_chat_model,
    importable: Callable[[str], bool] | None = None,
    fetch: Callable | None = None,
    run: Callable | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[Check]:
    """Every free doctor check for ``names`` (``"<kind>.<name>"``, all by
    default) and ``services`` (all by default)."""
    entries = roster_entries(cfg, names)
    wanted = _wanted_services(services)
    env = os.environ if environ is None else environ
    is_installed = importable or (lambda m: find_spec(m) is not None)
    http = fetch or _fetch_json
    runner = run or _run_cmd
    checks = [Check("config", "ok", "valid")]
    checks.extend(_provider_membership(cfg, entries))
    checks.extend(_extra_checks(entries, is_installed))
    credentials = _credential_checks(entries, env)
    checks.extend(credentials)
    if "search" in wanted:
        checks.append(_search_check(cfg, env))
    if "github" in wanted:
        checks.extend(_gh_checks(runner, root))
        checks.extend(_remote_checks(runner, root))
    checks.extend(_local_server_checks(entries, cfg, http))
    checks.extend(_model_checks(_with_credentials(entries, credentials), cfg, init, env))
    checks.extend(
        _detail_checks(entries, lambda entry: agent_detail(cfg, entry, init, env))
    )
    return checks


def route_text(cfg: dict, entry: dict) -> str:
    """Where the entry's calls go: the base URL, else the provider default."""
    provider = entry.get("provider") or ""
    return _base_url(cfg, provider, default_base_url(provider) or "provider default")


def default_base_url(provider: str) -> str | None:
    """Where a local provider listens by default; None for a hosted one."""
    if provider == "ollama":
        return OLLAMA_BASE_URL
    spec = REGISTRY.get(provider)
    return spec.defaults.get("base_url") if spec else None


def effort_text(entry: dict, build: Callable[[], Any]) -> str:
    """The effort a call actually sends: the level when the model lists it,
    otherwise ``none`` (with the dropped level named). ``build`` makes the
    model."""
    effort = entry.get("effort")
    if not effort:
        return "effort none"
    try:
        model = build()
    except Exception:  # doctor and /status must never crash on a provider's build error
        return f"effort {effort} (unverified)"
    if dropped_effort(entry, getattr(model, "profile", None)):
        return f"effort none ({effort} dropped)"
    return f"effort {effort}"


def agent_detail(cfg: dict, entry: dict, init: Callable, environ: Mapping[str, str]) -> str:
    """``provider/model · route · effort``: one line for /status and doctor."""
    return " · ".join([
        f"{entry.get('provider')}/{entry.get('model')}",
        route_text(cfg, entry),
        effort_text(
            entry, lambda: build_chat_model(cfg, entry, init=init, environ=environ)
        ),
    ])


def _detail_checks(
    entries: dict[str, dict], detail: Callable[[dict], str]
) -> list[Check]:
    return [Check(label, "ok", detail(entry)) for label, entry in entries.items()]


def _with_credentials(entries: dict[str, dict], credentials: list[Check]) -> dict[str, dict]:
    """The entries whose provider credential is not already reported
    missing: one actionable line beats a build error per agent."""
    missing = {c.name.removeprefix("provider ") for c in credentials if c.status == "error"}
    return {label: e for label, e in entries.items() if e.get("provider") not in missing}


def _wanted_services(services: Iterable[str] | None) -> frozenset[str]:
    """The service subset to check; an unknown name refuses loudly rather
    than silently under-checking the path."""
    wanted = ALL_SERVICES if services is None else frozenset(services)
    unknown = wanted - ALL_SERVICES
    if unknown:
        raise ValueError(f"unknown service: {', '.join(sorted(unknown))}")
    return wanted


def _search_check(cfg: dict, environ: Mapping[str, str]) -> Check:
    """Which agents can search: those on their provider's own web
    search, and the rest through ``search.provider`` (#182, ADR 0017)."""
    name = search_provider_name(cfg)
    provider = SEARCH_PROVIDERS.get(name) if name is not None else None
    native = _native_agents(cfg)
    uncovered = [a for a in NATIVE_SEARCH_AGENTS if a not in native]
    used = _used_provider(provider, uncovered)
    error = _search_provider_error(name, provider, used, environ)
    if error is not None:
        return error
    if provider is None and uncovered:
        return Check(
            "web search", "warning",
            f"{_agent_names(uncovered)} will have no web search. "
            "Set search.provider to enable it.",
        )
    return Check("web search", "ok", _search_detail(cfg, name, used, native))


def _used_provider(
    provider: SearchProvider | None, uncovered: list[str]
) -> SearchProvider | None:
    """``search.provider`` when a search agent still uses it. One no
    agent uses needs no credential: it must not block a run whose agents
    all search natively (#210 review)."""
    return provider if uncovered else None


def _native_agents(cfg: dict) -> list[str]:
    return [a for a in NATIVE_SEARCH_AGENTS if uses_native_search(cfg, a)]


def _search_provider_error(
    name: str | None,
    provider: SearchProvider | None,
    used: SearchProvider | None,
    environ: Mapping[str, str],
) -> Check | None:
    if name is not None and provider is None:
        known = ", ".join(sorted(SEARCH_PROVIDERS))
        return Check(
            "web search", "error",
            f"unknown search.provider {name!r}; choose {known}",
        )
    if used is not None and not environ.get(used.key_env):
        return Check(
            "web search", "error",
            f"{name} needs a credential; set {used.key_env}",
        )
    return None


def _search_detail(
    cfg: dict,
    name: str | None,
    provider: SearchProvider | None,
    native: list[str],
) -> str:
    parts = []
    if provider is not None:
        parts.append(f"{name} credential {provider.key_env} set")
    parts.extend(_native_detail(cfg, native))
    return "; ".join(parts)


def _native_detail(cfg: dict, native: list[str]) -> list[str]:
    """``PLANNER on OpenAI's web search``, one part per provider (#209)."""
    by_provider: dict[str, list[str]] = {}
    for agent in native:
        by_provider.setdefault(native_search_provider(cfg, agent), []).append(agent)
    return [
        f"{_agent_names(agents)} on {_KEY_OWNERS.get(owner, owner)}'s web search"
        for owner, agents in by_provider.items()
    ]


def _agent_names(agents: list[str]) -> str:
    return " and ".join(agent.upper() for agent in agents)


def _provider_membership(cfg: dict, entries: dict[str, dict]) -> list[Check]:
    known = ", ".join(sorted(REGISTRY))
    checks = [
        Check(label, "error",
              f"unknown provider {entry.get('provider')!r}; expected one of: {known}")
        for label, entry in entries.items()
        if entry.get("provider") not in REGISTRY
    ]
    checks.extend(
        Check(f"providers.{name}", "warning",
              f"unknown provider {name!r} in the providers map")
        for name in (cfg.get("providers") or {})
        if name not in REGISTRY
    )
    return checks


def _used_providers(entries: dict[str, dict]) -> list[str]:
    providers = {e.get("provider") for e in entries.values()}
    return sorted(p for p in providers if p is not None)


def _extra_checks(entries: dict[str, dict], importable: Callable[[str], bool]) -> list[Check]:
    checks: list[Check] = []
    for provider in _used_providers(entries):
        spec = REGISTRY.get(provider)
        if spec is None:
            continue
        if importable(spec.module):
            checks.append(Check(f"provider {provider}", "ok",
                                f"extra '{spec.extra}' installed ({spec.module})"))
        else:
            checks.append(Check(f"provider {provider}", "error",
                                f"missing package {spec.module}; "
                                f'run: uv tool install "k0ntrol-cli[{spec.extra}]"'))
    return checks


def _credential_checks(entries: dict[str, dict], environ: Mapping[str, str]) -> list[Check]:
    checks = []
    for provider in _used_providers(entries):
        check = _credential_check(provider, environ)
        if check is not None:
            checks.append(check)
    return checks


VERTEX_LOGIN = "gcloud auth application-default login"
_KEY_OWNERS = {"openai": "OpenAI", "anthropic": "Anthropic", "openrouter": "OpenRouter",
               "gemini": "Gemini"}


def _credential_check(provider: str, environ: Mapping[str, str]) -> Check | None:
    spec = REGISTRY.get(provider)
    if spec is None or not spec.credentials:
        return None
    present = [v for v in spec.credentials if environ.get(v)]
    name = f"provider {provider}"
    if present:
        return Check(name, "ok", f"credential {present[0]} set")
    if spec.credentials_required:
        return Check(name, "error",
                     f"{_KEY_OWNERS.get(provider, provider)} key missing: "
                     f"export {spec.credentials[0]}=…")
    names = ", ".join(spec.credentials)
    return Check(name, "warning",
                 f"no credential in env ({names}); "
                 "the provider's credential chain may still supply one")


def _gh_checks(run: Callable, root: Path | None) -> list[Check]:
    code, output = run(["gh", "auth", "status"], root)
    if code is None:
        return [Check("gh", "error", "gh is not on PATH; install the GitHub CLI")]
    if code != 0:
        tail = output.strip().splitlines()[-1] if output.strip() else f"exit {code}"
        return [Check("gh", "error", f"gh is not logged in (run: gh auth login): {tail}")]
    return [Check("gh", "ok", _gh_login(output))]


def _gh_login(output: str) -> str:
    match = re.search(r"account (\S+)", output)
    return f"logged in as {match.group(1)}" if match else "authenticated"


def _remote_checks(run: Callable, root: Path | None) -> list[Check]:
    code, _ = run(["git", "remote", "get-url", "origin"], root)
    if code == 0:
        return [Check("remote", "ok", "remote 'origin' configured")]
    return [Check("remote", "error",
                  "no git remote 'origin'; a run cannot push its change")]


def _local_server_checks(entries: dict[str, dict], cfg: dict, fetch: Callable) -> list[Check]:
    checks = []
    for provider in _used_providers(entries):
        if provider == "ollama":
            models = _used_models(entries, "ollama")
            checks.extend(_ollama_checks(_base_url(cfg, "ollama", OLLAMA_BASE_URL),
                                         models, fetch))
        elif provider in ("lmstudio", "mlx"):
            base_url = _base_url(cfg, provider, default_base_url(provider) or "")
            checks.extend(_model_list_checks(provider, base_url,
                                             _used_models(entries, provider), fetch))
    return checks


def _ollama_checks(base_url: str, models: list[str], fetch: Callable) -> list[Check]:
    try:
        fetch(f"{base_url}/api/version")
    except Exception as error:
        return [Check("provider ollama", "error",
                      f"not reachable at {base_url}: {_short(error)}")]
    checks = [Check("provider ollama", "ok", f"reachable at {base_url}")]
    for model in models:
        checks.append(_ollama_model_check(base_url, model, fetch))
    return checks


def _ollama_model_check(base_url: str, model: str, fetch: Callable) -> Check:
    try:
        info = fetch(f"{base_url}/api/show", {"model": model})
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return Check("provider ollama", "error",
                         f"model {model!r} is not pulled")
        return Check("provider ollama", "error",
                     f"/api/show for {model!r} failed: {_short(error)}")
    except Exception as error:
        return Check("provider ollama", "error",
                     f"/api/show for {model!r} failed: {_short(error)}")
    capabilities = info.get("capabilities")
    if capabilities is None:
        return Check("provider ollama", "warning",
                     f"tool-calling capability of {model!r} is unknown")
    if "tools" in capabilities:
        return Check("provider ollama", "ok", f"{model} can call tools")
    return Check("provider ollama", "error", f"{model} cannot call tools")


def _model_list_checks(
    provider: str, base_url: str, models: list[str], fetch: Callable
) -> list[Check]:
    """LM Studio and MLX: both list their models at ``/models``."""
    name = f"provider {provider}"
    try:
        data = fetch(f"{base_url}/models")
    except Exception as error:
        hint = f"; start it with: {MLX_START}" if provider == "mlx" else ""
        return [Check(name, "error",
                      f"not reachable at {base_url}: {_short(error)}{hint}")]
    listed = {item.get("id") for item in data.get("data", [])}
    return [Check(name, "ok", f"reachable at {base_url}"),
            *(_listed_model_check(provider, model, model in listed) for model in models)]


def _listed_model_check(provider: str, model: str, listed: bool) -> Check:
    name = f"provider {provider}"
    if provider == "mlx":
        if listed:
            return Check(name, "ok", f"{model} is available")
        return Check(name, "warning",
                     f"model {model!r} is not listed; the server will try to "
                     "load it on the first call")
    if listed:
        return Check(name, "ok", f"{model} is loaded")
    return Check(name, "error", f"model {model!r} is not loaded in LM Studio")


def _model_checks(entries: dict[str, dict], cfg: dict,
                  init: Callable, environ: Mapping[str, str]) -> list[Check]:
    checks: list[Check] = []
    for label, entry in entries.items():
        provider = entry.get("provider")
        if provider not in REGISTRY:
            continue
        model = _build_or_report(checks, label, cfg, entry, init, environ)
        if model is not None:
            checks.extend(_profile_checks(label, provider, entry, model))
        checks.extend(_num_ctx_checks(label, provider, cfg, entry))
    return checks


def _build_or_report(checks: list[Check], label: str, cfg: dict,
                     entry: dict, init: Callable, environ: Mapping[str, str]):
    try:
        return build_chat_model(cfg, entry, init=init, environ=environ)
    except (ImportError, ModuleNotFoundError):
        return None  # the extra check already reports the missing package
    except Exception as error:
        checks.append(Check(label, "error",
                            f"cannot build model: {_build_error(entry, error)}"))
        return None


def _build_error(entry: dict, error: Exception) -> str:
    """k0's own words for a LangChain credential error, never its text."""
    if isinstance(error, ProviderError):
        return str(error)
    text = str(error).lower()
    if "credential" in text or "api_key" in text:
        return _credential_error(entry.get("provider") or "", text) or _short(error)
    return _short(error)


def _credential_error(provider: str, text: str) -> str | None:
    if provider == "vertex" and "credential" in text:
        return f"no Google Cloud credentials; run: {VERTEX_LOGIN}"
    spec = REGISTRY.get(provider)
    if spec is None or not spec.credentials:
        return None
    return f"{' or '.join(spec.credentials)} is not set"


def _profile_checks(label: str, provider: str, entry: dict, model) -> list[Check]:
    profile = getattr(model, "profile", None)
    checks = []
    calling = _tool_calling_check(label, provider, profile)
    if calling is not None:
        checks.append(calling)
    dropped = dropped_effort(entry, profile)
    if dropped:
        checks.append(Check(label, "warning",
                            f"effort {dropped!r} dropped; the model does not "
                            "list that level"))
    return checks


def _tool_calling_check(label: str, provider: str, profile: Mapping | None) -> Check | None:
    # Ollama's /api/show probe is authoritative; no profile warning for it.
    if provider == "ollama":
        return None
    if provider in _LOCAL_PROVIDERS:
        return Check(label, "warning",
                     "tool calling cannot be verified behind this provider; "
                     "'k0 doctor --live' proves it")
    tool_calling = (profile or {}).get("tool_calling")
    if tool_calling is True:
        return Check(label, "ok", "model profile can call tools")
    if tool_calling is False:
        return Check(label, "error", "model profile reports no tool calling")
    return Check(label, "warning",
                 "tool-calling ability is unknown for this model")


def _num_ctx_checks(label: str, provider: str, cfg: dict, entry: dict) -> list[Check]:
    if provider != "ollama":
        return []
    num_ctx = model_kwargs(cfg, entry).get("num_ctx")
    if isinstance(num_ctx, int) and num_ctx < OLLAMA_MIN_NUM_CTX:
        return [Check(label, "warning",
                      f"num_ctx {num_ctx} is below {OLLAMA_MIN_NUM_CTX}; "
                      "agent prompts will truncate")]
    return []


def tool_calling_models(
    provider: str, base_url: str | None = None, *, fetch: Callable | None = None
) -> list[str]:
    """Installed models that can call tools on a local provider.

    Ollama lists pulled models via ``/api/tags`` and probes each with
    ``/api/show`` (``tools`` capability); LM Studio's ``/v1/models`` reports
    ``tool_use`` per item; MLX's lists ids only, so every id is returned and
    ``k0 doctor --live`` proves tool calling. Anything else returns ``[]``.
    """
    lister = _MODEL_LISTERS.get(provider)
    if lister is None:
        return []
    return lister(fetch or _fetch_json, base_url or default_base_url(provider) or "")


def _ollama_tool_models(fetch: Callable, base: str) -> list[str]:
    data = fetch(f"{base}/api/tags")
    names = [m.get("name") for m in data.get("models", [])]
    return [n for n in names if n and _ollama_tool_capable(base, n, fetch)]


def _ollama_tool_capable(base: str, model: str, fetch: Callable) -> bool:
    try:
        info = fetch(f"{base}/api/show", {"model": model})
    except Exception:
        return False
    return "tools" in (info.get("capabilities") or ())


def _lmstudio_tool_models(fetch: Callable, base: str) -> list[str]:
    data = fetch(f"{base}/models")
    return [
        item["id"]
        for item in data.get("data", [])
        if "tool_use" in (item.get("capabilities") or ())
    ]


def _mlx_models(fetch: Callable, base: str) -> list[str]:
    return [item["id"] for item in fetch(f"{base}/models").get("data", [])]


_MODEL_LISTERS: dict[str, Callable[[Callable, str], list[str]]] = {
    "ollama": _ollama_tool_models,
    "lmstudio": _lmstudio_tool_models,
    "mlx": _mlx_models,
}


def _used_models(entries: dict[str, dict], provider: str) -> list[str]:
    return sorted({e["model"] for e in entries.values()
                   if e.get("provider") == provider})


def _base_url(cfg: dict, provider: str, default: str) -> str:
    provider_cfg = (cfg.get("providers") or {}).get(provider) or {}
    return provider_cfg.get("base_url") or default


@tool
def _ping() -> str:
    """Confirm the model can call tools. Always call it when asked."""
    return "pong"


def live_checks(
    cfg: dict,
    *,
    names: Iterable[str] | None = None,
    init: Callable = init_chat_model,
    environ: Mapping[str, str] | None = None,
) -> list[Check]:
    """`--live`: one tiny tool-call round trip per distinct (provider, model).

    Tools are bound but ``tool_choice`` is never forced; a model that answers
    in prose instead of calling ``_ping`` is an error.
    """
    entries = roster_entries(cfg, names)
    seen: dict[tuple[Any, Any], tuple[str, dict]] = {}
    for label, entry in entries.items():
        seen.setdefault((entry.get("provider"), entry.get("model")), (label, entry))
    return [_live_check(label, entry, cfg, init, environ)
            for (label, entry) in seen.values()]


def _live_check(label, entry, cfg, init, environ) -> Check:
    pair = f"{entry.get('provider')}:{entry.get('model')}"
    try:
        model = build_chat_model(cfg, entry, init=init, environ=environ)
        reply = model.bind_tools([_ping]).invoke(
            [HumanMessage(content="Call the `_ping` tool.")])
    except Exception as error:
        return Check(label, "error",
                     f"{pair} live call failed: {_build_error(entry, error)}")
    if getattr(reply, "tool_calls", None):
        return Check(label, "ok", f"{pair} made a tool call")
    return Check(label, "error", f"{pair} answered without a tool call")


def _short(error: Exception) -> str:
    text = str(error) or type(error).__name__
    return text[:200]


def _run_cmd(argv: list[str], root: Path | None) -> tuple[int | None, str]:
    """Run a check command as the user (unscrubbed env, short timeout)."""
    try:
        proc = subprocess.run(argv, cwd=root, capture_output=True, text=True,
                              timeout=15, check=False)
    except OSError:
        return (None, f"cannot run {argv[0]}")
    except subprocess.TimeoutExpired:
        return (None, f"{argv[0]} timed out")
    return (proc.returncode, proc.stdout + proc.stderr)


def _fetch_json(url: str, payload: Mapping | None = None, timeout: float = 5.0):
    """GET ``url`` (or POST ``payload`` as JSON) and decode the JSON body."""
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())
