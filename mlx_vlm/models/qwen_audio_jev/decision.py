import math
from dataclasses import dataclass

import mlx.core as mx


@dataclass
class Question:
    kind: str
    instructions: str
    criteria: dict | list
    score_values: list | None

    @classmethod
    def prepare(cls, name, question, config, streaming=False):
        kind = question.get("type", "choice")
        instructions = question.get("instructions")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(instructions, str)
            or not instructions.strip()
        ):
            raise ValueError("Jev requires a question name and nonempty instructions")
        criteria = question.get("criteria")
        if kind in ("noul", "bool"):
            kind = "noul"
            if criteria is None:
                if streaming:
                    criteria = {
                        "true": "The proposition is supported by the audio.",
                        "false": "The proposition is not supported by the audio.",
                    }
                else:
                    criteria = {
                        "true": "The proposition in the question is true.",
                        "false": "The proposition in the question is false.",
                    }
            if (
                not isinstance(criteria, dict)
                or set(criteria) != {"true", "false"}
                or not all(isinstance(v, str) and v.strip() for v in criteria.values())
            ):
                raise ValueError("Boolean criteria must describe true and false")
        elif kind == "choice":
            if isinstance(criteria, (list, tuple)):
                if not all(isinstance(k, str) for k in criteria) or len(
                    set(criteria)
                ) != len(criteria):
                    raise ValueError("Choice labels must be distinct strings")
                criteria = {k: k for k in criteria}
            if (
                not isinstance(criteria, dict)
                or not 2 <= len(criteria) <= config.max_choice_options
                or not all(
                    isinstance(k, str)
                    and k.strip()
                    and (v is None or isinstance(v, str) and v.strip())
                    for k, v in criteria.items()
                )
            ):
                raise ValueError(
                    f"Choice requires 2–{config.max_choice_options} named options"
                )
        elif kind == "score":
            if (
                not isinstance(criteria, (list, tuple))
                or not 2 <= len(criteria) <= config.max_score_levels
                or not all(isinstance(v, str) and v.strip() for v in criteria)
                or len(set(criteria)) != len(criteria)
            ):
                raise ValueError(
                    f"Score requires 2–{config.max_score_levels} distinct ordered level descriptions"
                )
            criteria = list(criteria)
        else:
            raise ValueError(f"Unsupported Jev decision type {kind!r}")
        values = question.get("score_values")
        if values is not None and (
            kind != "score"
            or not isinstance(values, (list, tuple))
            or len(values) != len(criteria)
            or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
            or any(a >= b for a, b in zip(values, values[1:]))
        ):
            raise ValueError(
                "score_values must give one finite, increasing number per score level"
            )
        return cls(kind, instructions, criteria, values)

    def prompt(self, streaming=False):
        criteria = self.criteria
        if self.kind == "score" and streaming:
            criteria = {str(i): v for i, v in enumerate(criteria)}
        return {
            "type": self.kind,
            "instructions": self.instructions,
            "criteria": criteria,
        }

    def probabilities(self, logits):
        if self.kind == "noul":
            return mx.sigmoid(logits.noul_logits.astype(mx.float32))
        values = logits.choice_logits if self.kind == "choice" else logits.score_logits
        return mx.softmax(values[..., : len(self.criteria)].astype(mx.float32), axis=-1)

    def answer(self, probabilities):
        if self.kind == "noul":
            return {
                "type": "bool",
                "value": probabilities >= 0.5,
                "probability": probabilities,
            }
        if self.kind == "choice":
            scores = dict(zip(self.criteria, probabilities))
            return {
                "type": "choice",
                "value": max(scores, key=scores.get),
                "probabilities": scores,
            }
        levels = {str(i): level for i, level in enumerate(self.criteria)}
        metadata = {"legend": levels}
        if self.score_values is not None:
            metadata["mapped_score"] = sum(
                p * v for p, v in zip(probabilities, self.score_values)
            )
            metadata["score_values"] = self.score_values
        return {
            "type": "score",
            "value": sum(i * p for i, p in enumerate(probabilities)),
            "probabilities": dict(zip(levels, probabilities)),
            "metadata": metadata,
        }
