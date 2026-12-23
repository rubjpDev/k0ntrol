import pytest

from k0ntrol import __version__
from k0ntrol.cli import main


def test_version_flag_prints_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_help_flag_shows_k0_usage(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "usage: k0" in capsys.readouterr().out


def test_no_args_opens_a_session(capsys, monkeypatch):
    answers = iter(["/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main([]) == 0
    captured = capsys.readouterr()
    assert "usage: k0" not in captured.out
    assert captured.err == ""


def test_no_args_config_error_does_not_open_a_session(capsys, monkeypatch):
    from k0ntrol.config import ConfigError

    def boom(path):
        raise ConfigError("test_cmd: must be a non-empty string")

    monkeypatch.setattr("k0ntrol.cli.load_config", boom)

    def refuse_input(prompt=""):
        raise AssertionError("session opened")

    monkeypatch.setattr("builtins.input", refuse_input)
    assert main([]) == 1
    assert capsys.readouterr().err == "config error: test_cmd: must be a non-empty string\n"


def test_bulk_read_is_not_a_command(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["bulk-read", "--question", "q", "--paths", "a.py"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_ask_streams_the_answer_on_one_line(capsys, monkeypatch, tmp_path):
    """Deltas print without line breaks; the next line starts on its own."""
    from k0ntrol.frontends import session

    def fake_ask(question, **kwargs):
        for delta in ("an ", "answer"):
            kwargs["on_text"](delta)
        kwargs["write"]("model codebase-info ok")

    real = session.run_session
    monkeypatch.setattr(
        "k0ntrol.cli.run_session", lambda *a, **k: real(*a, ask=fake_ask, **k)
    )
    monkeypatch.chdir(tmp_path)
    answers = iter(["/codebase-info what is x?", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    assert main([]) == 0
    assert "an answer\nmodel codebase-info ok\n" in capsys.readouterr().out


def test_help_says_bare_k0_opens_the_repl_and_doctor_is_honest_about_live(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "REPL" in out
    assert "without spending tokens" not in out
    with pytest.raises(SystemExit):
        main(["doctor", "--help"])
    assert "--live" in capsys.readouterr().out


class _Tty:
    def isatty(self):
        return True


def test_a_dumb_terminal_gets_the_plain_front(monkeypatch):
    from k0ntrol import cli

    monkeypatch.setattr(cli.sys, "stdin", _Tty())
    monkeypatch.setattr(cli.sys, "stdout", _Tty())
    monkeypatch.setattr(cli.Terminal, "open", lambda **_: "terminal")
    monkeypatch.setenv("TERM", "xterm-256color")
    assert cli._terminal_ui() == "terminal"
    monkeypatch.setenv("TERM", "dumb")
    assert cli._terminal_ui() is None


def test_a_dumb_session_prints_only_ascii_without_colour(capsys, monkeypatch):
    monkeypatch.setenv("TERM", "dumb")
    prompts = []
    answers = iter(["/help", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or next(answers))
    assert main([]) == 0
    out = capsys.readouterr().out
    assert out.isascii()
    assert "\x1b" not in out
    assert all(prompt.isascii() for prompt in prompts)
    assert "k0ntrol" in out
