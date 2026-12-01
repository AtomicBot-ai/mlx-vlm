import importlib
import sys
from unittest.mock import Mock

import pytest

from mlx_vlm.evals.math_vista import evaluate_answer, normalize_answer

INTEGER_PROBLEM = {"question_type": "free_form", "answer_type": "integer"}


@pytest.mark.parametrize(
    "response, expected",
    [
        ("I count 7 birds in the picture. However, two are partly hidden.", "7"),
        ("There are 12 people, standing in a row,", "12"),
        ("The population grew to 7,518 people, then fell.", "7518"),
    ],
)
def test_math_vista_integer_ignores_commas_in_prose(response, expected):
    prediction = normalize_answer(response, INTEGER_PROBLEM)

    assert prediction == expected
    assert evaluate_answer(prediction, expected)


@pytest.mark.parametrize("name", ["math_vista", "mmmu", "mmstar", "ocrbench"])
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_eval_model_loading_requires_explicit_trust(
    monkeypatch, name, trust_remote_code
):
    runner = importlib.import_module(f"mlx_vlm.evals.{name}")
    argv = [name, "--model", "checkpoint"]
    if trust_remote_code:
        argv.append("--trust-remote-code")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(runner, "load_dataset", Mock(return_value=[]))
    load = Mock(side_effect=StopIteration)
    monkeypatch.setattr(runner, "load", load)
    with pytest.raises(StopIteration):
        runner.main()
    load.assert_called_once_with(
        "checkpoint", adapter_path=None, trust_remote_code=trust_remote_code
    )


def test_math_vista_explicit_integer_answer_takes_precedence_over_last_number():
    response = "The answer is 1,024 after doubling 512."

    assert normalize_answer(response, INTEGER_PROBLEM) == "1024"
