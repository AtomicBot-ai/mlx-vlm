"""Ergo tokenization, response channels, and turn-ending tokens."""

from transformers.tokenization_utils_tokenizers import TokenizersBackend

from ..base import install_auto_processor_patch, load_chat_template


def _template(schema):
    if not isinstance(schema, dict):
        return schema
    # Older Transformers accepts repeated fields but not the legacy join option.
    return {
        **schema,
        "fields": {
            name: {key: value for key, value in field.items() if key != "join"}
            for name, field in schema.get("fields", {}).items()
        },
    }


def _join(parsed):
    if isinstance(parsed, dict):
        parsed = dict(parsed)
        for name in ("content", "reasoning_content"):
            if isinstance(parsed.get(name), list):
                parsed[name] = "".join(parsed[name])
    return parsed


class _ResponseParser:
    def __init__(self, parser):
        self._parser = parser

    def __getattr__(self, name):
        return getattr(self._parser, name)

    def feed(self, text):
        return self._parser.feed(text)

    def finalize(self):
        message, events = self._parser.finalize()
        return _join(message), events


class ErgoTokenizer:
    def __init__(self, tokenizer):
        object.__setattr__(self, "_tokenizer", tokenizer)
        tokenizer.response_template = _template(tokenizer.response_template)
        self.additional_eos_token_ids = tokenizer.convert_tokens_to_ids(
            ["<eos>", "<ctrl100>"]
        )

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __setattr__(self, name, value):
        setattr(self._tokenizer, name, value)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)

    def __len__(self):
        return len(self._tokenizer)

    def parse_response(self, response, schema=None, *, prefix=None, tools=None):
        return _join(
            self._tokenizer.parse_response(
                response, _template(schema), prefix=prefix, tools=tools
            )
        )

    def get_response_parser(self, response_template=None, *, prefix=None, tools=None):
        return _ResponseParser(
            self._tokenizer.get_response_parser(
                _template(response_template), prefix=prefix, tools=tools
            )
        )


class ErgoProcessor:
    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        # The published tokenizer.json contains the complete BPE pipeline. Loading
        # it directly also supports runtimes predating Transformers' Ergo class.
        tokenizer = TokenizersBackend.from_pretrained(model_path, **kwargs)
        tokenizer = load_chat_template(tokenizer, model_path)
        return ErgoTokenizer(tokenizer)


install_auto_processor_patch("ergo", ErgoProcessor)
