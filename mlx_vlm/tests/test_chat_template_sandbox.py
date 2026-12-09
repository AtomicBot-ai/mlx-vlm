"""Sandboxed Jinja rendering for processor chat templates."""

from __future__ import annotations

import importlib
from datetime import datetime
from types import SimpleNamespace

import pytest
from jinja2 import Template
from jinja2.exceptions import SecurityError, TemplateError, UndefinedError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from mlx_vlm.models.chat_template import render_chat_template

NORMAL_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "User: {{ message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}"
    "Assistant: {{ message['content'] }}\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}Assistant: {% endif %}"
)

NORMAL_MESSAGES = [
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi there"},
]

PROCESSOR_SPECS = (
    ("mlx_vlm.models.molmo2.processing", "Molmo2Processor"),
    ("mlx_vlm.models.molmo.processing_molmo", "MolmoProcessor"),
    (
        "mlx_vlm.models.ernie4_5_moe_vl.processing_ernie4_5_moe_vl",
        "Ernie4_5_VLProcessor",
    ),
    ("mlx_vlm.models.kimi_vl.processing_kimi_vl", "KimiVLProcessor"),
    ("mlx_vlm.models.phi3_v.processing_phi3_v", "Phi3VProcessor"),
    (
        "mlx_vlm.models.locateanything.processing_locateanything",
        "LocateAnythingProcessor",
    ),
)

ATTR_ESCAPE_TEMPLATES = (
    "{{ ''.__class__.__mro__ }}",
    "{{ ''.__class__.__subclasses__ }}",
    # str.format reaching attributes (CVE-2024-56326)
    "{{ '{0.__class__.__mro__}'.format('') }}",
)


def _processor(module_name: str, class_name: str):
    module = importlib.import_module(module_name)
    return object.__new__(getattr(module, class_name))


def _processor_with_checkpoint_template(module_name, class_name, template):
    """A processor whose template comes from the checkpoint, not the call."""
    processor = _processor(module_name, class_name)
    processor.chat_template = template
    processor.tokenizer = SimpleNamespace(chat_template=template)
    return processor


def test_normal_chat_template_renders_identically():
    expected = Template(NORMAL_CHAT_TEMPLATE).render(
        messages=NORMAL_MESSAGES,
        add_generation_prompt=True,
    )
    assert expected == "User: hello\nAssistant: hi there\nAssistant: "
    assert (
        render_chat_template(
            NORMAL_CHAT_TEMPLATE,
            messages=NORMAL_MESSAGES,
            add_generation_prompt=True,
        )
        == expected
    )


@pytest.mark.parametrize("template", ATTR_ESCAPE_TEMPLATES)
def test_attribute_escape_is_rejected(template: str):
    Template(template).render()
    with pytest.raises(SecurityError):
        render_chat_template(template)


def test_chat_template_env_is_sandboxed():
    from mlx_vlm.models.chat_template import _get_chat_template_env

    assert isinstance(_get_chat_template_env(), ImmutableSandboxedEnvironment)


# Block tags on their own lines and ``tojson`` are where a different
# environment configuration would change the rendered prompt.
MULTILINE_CHAT_TEMPLATE = (
    "{% for message in messages %}\n"
    "{% if message['role'] == 'user' %}\n"
    "  User: {{ message['content'] }}\n"
    "{% endif %}\n"
    "{% endfor %}\n"
    "{{ tools|tojson }}"
)

MULTILINE_CONTEXT = {
    "messages": NORMAL_MESSAGES,
    "tools": {"name": "<lookup>", "note": "a & 'b'"},
}


def test_whitespace_and_tojson_render_identically():
    expected = Template(MULTILINE_CHAT_TEMPLATE).render(**MULTILINE_CONTEXT)
    assert render_chat_template(MULTILINE_CHAT_TEMPLATE, **MULTILINE_CONTEXT) == (
        expected
    )


def test_raise_exception_and_strftime_now_are_available():
    with pytest.raises(TemplateError, match="boom"):
        render_chat_template('{{ raise_exception("boom") }}')
    assert render_chat_template(
        '{{ strftime_now("%Y-%m-%d") }}'
    ) == datetime.now().strftime("%Y-%m-%d")


def test_loopcontrols_continue_is_supported():
    rendered = render_chat_template(
        "{% for x in items %}"
        "{% if x == 2 %}{% continue %}{% endif %}"
        "{{ x }}"
        "{% endfor %}",
        items=[1, 2, 3],
    )
    assert rendered == "13"


@pytest.mark.parametrize(
    "template",
    [
        "{% set ns = namespace(_private=1) %}",
        "{% set ns = namespace({'_private': 1}) %}",
        "{% set ns = namespace() %}{% set ns._private = 1 %}",
    ],
    ids=["keyword", "mapping", "assignment"],
)
def test_namespace_rejects_private_names(template):
    with pytest.raises(SecurityError, match="_private"):
        render_chat_template(template)


def test_namespace_preserves_public_fields_across_loop_iterations():
    template = (
        "{% set ns = namespace({'count': 0}, self='images') %}"
        "{% for message in messages %}{% set ns.count = ns.count + 1 %}{% endfor %}"
        "{{ ns.self }}={{ ns.count }}"
    )
    assert render_chat_template(template, messages=NORMAL_MESSAGES) == "images=2"


@pytest.mark.parametrize("module_name,class_name", PROCESSOR_SPECS)
def test_processors_render_normal_templates_identically(module_name, class_name):
    expected = Template(NORMAL_CHAT_TEMPLATE).render(
        messages=NORMAL_MESSAGES,
        add_generation_prompt=True,
    )
    rendered = _processor(module_name, class_name).apply_chat_template(
        NORMAL_MESSAGES,
        chat_template=NORMAL_CHAT_TEMPLATE,
        add_generation_prompt=True,
        tokenize=False,
    )
    assert rendered == expected


@pytest.mark.parametrize("module_name,class_name", PROCESSOR_SPECS)
@pytest.mark.parametrize("template", ATTR_ESCAPE_TEMPLATES)
def test_processors_reject_attribute_escape(module_name, class_name, template):
    with pytest.raises(SecurityError):
        _processor(module_name, class_name).apply_chat_template(
            [{"role": "user", "content": "hi"}],
            chat_template=template,
            tokenize=False,
        )


@pytest.mark.parametrize("module_name,class_name", PROCESSOR_SPECS)
def test_processors_sandbox_the_checkpoint_template(module_name, class_name):
    processor = _processor_with_checkpoint_template(
        module_name, class_name, ATTR_ESCAPE_TEMPLATES[0]
    )
    with pytest.raises(SecurityError):
        processor.apply_chat_template(
            [{"role": "user", "content": "hi"}], tokenize=False
        )


def test_attr_filter_cannot_reach_internals():
    # The |attr filter (CVE-2025-27516) yields Undefined instead of raising.
    rendered = render_chat_template("{{ ''|attr('__class__')|attr('__mro__') }}")
    assert rendered == ""


def test_template_cannot_mutate_the_callers_messages():
    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(UndefinedError):
        render_chat_template(
            "{% set _ = dict.update(messages[0], {'role': 'x'}) %}", messages=messages
        )
    assert messages == [{"role": "user", "content": "hi"}]
    assert render_chat_template("{{ dict(a=1)['a'] }}") == "1"


@pytest.mark.parametrize(
    "template,error",
    [
        ("{% set a = [] %}{% set _ = a.append(1) %}", SecurityError),
        ("{% for i in range(100001) %}{% endfor %}", OverflowError),
    ],
)
def test_sandbox_refuses_mutation_and_huge_ranges(template, error):
    # Rendered by plain Jinja before; refused now, as in transformers.
    Template(template).render()
    with pytest.raises(error):
        render_chat_template(template)


def test_old_jinja_is_refused(monkeypatch):
    import jinja2

    from mlx_vlm.models import chat_template

    monkeypatch.setattr(chat_template, "_CHAT_TEMPLATE_ENV", None)
    monkeypatch.setattr(jinja2, "__version__", "3.1.5")
    with pytest.raises(ImportError, match="3.1.6"):
        render_chat_template("x")
