"""Sandboxed Jinja rendering for model chat templates."""

from __future__ import annotations

from datetime import datetime
from typing import Any

_CHAT_TEMPLATE_ENV = None


def _get_chat_template_env():
    """Return a shared sandboxed Jinja environment for chat templates.

    ``ImmutableSandboxedEnvironment`` with the ``loopcontrols`` extension and
    the ``raise_exception`` and ``strftime_now`` helpers that Hugging Face
    transformers also provides. Whitespace handling and the ``tojson`` filter
    are left at Jinja's defaults, so a template that rendered before renders
    to the same string now.
    """
    global _CHAT_TEMPLATE_ENV
    if _CHAT_TEMPLATE_ENV is not None:
        return _CHAT_TEMPLATE_ENV

    try:
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError as exc:
        raise ImportError("jinja2 is required for apply_chat_template") from exc

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def strftime_now(format):
        return datetime.now().strftime(format)

    env = ImmutableSandboxedEnvironment(extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    _CHAT_TEMPLATE_ENV = env
    return env


def compile_chat_template(chat_template: str):
    """Compile a chat template with a sandboxed Jinja environment."""
    return _get_chat_template_env().from_string(chat_template)


def render_chat_template(chat_template: str, **context: Any) -> str:
    """Render a chat template with a sandboxed Jinja environment."""
    return compile_chat_template(chat_template).render(**context)
