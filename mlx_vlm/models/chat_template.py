"""Sandboxed Jinja rendering for model chat templates."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

_MIN_JINJA_VERSION = (3, 1, 6)
_CHAT_TEMPLATE_ENV = None


def _get_chat_template_env():
    """Return a shared sandboxed Jinja environment for chat templates.

    ``ImmutableSandboxedEnvironment`` with the ``loopcontrols`` extension and
    the ``raise_exception`` and ``strftime_now`` helpers that Hugging Face
    transformers also provides. Whitespace handling and the ``tojson`` filter
    are left at Jinja's defaults, so a template the sandbox allows renders to
    the same string as before.

    What the sandbox refuses, as transformers does: access to underscore
    attributes, storing underscore-prefixed names on namespaces, in-place
    mutation (``list.append``, ``dict.update`` and similar), and ``range``
    above 100000 items.
    """
    global _CHAT_TEMPLATE_ENV
    if _CHAT_TEMPLATE_ENV is not None:
        return _CHAT_TEMPLATE_ENV

    try:
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError as exc:
        raise ImportError("jinja2 is required for apply_chat_template") from exc

    version = tuple(int(part) for part in re.findall(r"\d+", jinja2.__version__)[:3])
    if version < _MIN_JINJA_VERSION:
        # Older versions have known sandbox escapes (CVE-2024-56326,
        # CVE-2025-27516), and a checkpoint's chat template is untrusted.
        raise ImportError(
            "apply_chat_template requires jinja2>=3.1.6, but found "
            f"{jinja2.__version__}. Upgrade it with `pip install -U jinja2`."
        )

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    class TemplateDict:
        # ``dict`` as a template global is the class itself, so the sandbox's
        # mutation check (which looks at instances) lets ``dict.update(x, ...)``
        # change the caller's objects. Expose construction only.
        def __call__(self, *args, **kwargs):
            return dict(*args, **kwargs)

        def fromkeys(self, *args, **kwargs):
            return dict.fromkeys(*args, **kwargs)

    def check_namespace_key(name):
        if isinstance(name, str) and name.startswith("_"):
            raise jinja2.exceptions.SecurityError(
                f"Chat templates cannot set private namespace attribute {name!r}."
            )

    class TemplateNamespace(jinja2.utils.Namespace):
        def __init__(self, /, *args, **kwargs):
            # A positional-only receiver preserves namespace(self=...) as data.
            attrs = dict(*args, **kwargs)
            for name in attrs:
                check_namespace_key(name)
            super().__init__(attrs)

        def __setitem__(self, name, value):
            check_namespace_key(name)
            super().__setitem__(name, value)

    def strftime_now(format):
        return datetime.now().strftime(format)

    env = ImmutableSandboxedEnvironment(extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    env.globals["dict"] = TemplateDict()
    env.globals["namespace"] = TemplateNamespace
    _CHAT_TEMPLATE_ENV = env
    return env


def compile_chat_template(chat_template: str):
    """Compile a chat template with a sandboxed Jinja environment."""
    return _get_chat_template_env().from_string(chat_template)


def render_chat_template(chat_template: str, **context: Any) -> str:
    """Render a chat template with a sandboxed Jinja environment."""
    return compile_chat_template(chat_template).render(**context)
