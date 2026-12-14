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


def test_mmmu_options_with_commas_keep_their_letters():
    from mlx_vlm.evals.mmmu import process_question

    example = {
        "question": "Which statement is true?",
        "options": "['Yes, it can be grown in culture.', 'No', \"It's unknown\"]",
    }

    assert process_question(example) == (
        "Which statement is true?\n\nOptions:"
        "\nA. Yes, it can be grown in culture."
        "\nB. No"
        "\nC. It's unknown"
    )


@pytest.mark.parametrize("answer", ["G", "H", "I", "J"])
def test_mmmu_eval_scores_options_beyond_f(tmp_path, answer):
    import json

    from mlx_vlm.evals.mmmu import MMMU_eval

    eval_file = tmp_path / "model_MMMU_validation.csv"
    data = [
        {
            "prediction": f"The answer is {answer}.",
            "answer": answer,
            "subject": "Biology",
        },
        {
            "prediction": "The answer is A, judging by the figure.",
            "answer": answer,
            "subject": "Biology",
        },
    ]

    MMMU_eval(data, str(eval_file))

    scores = json.loads((tmp_path / "model_MMMU_validation_score.json").read_text())
    assert [line["score"] for line in data] == [1, 0]
    assert scores["overall_accuracy"] == 0.5


@pytest.mark.parametrize(
    "prediction, answer, expected",
    [
        ("The correct option is given by (C).", "C", 1),
        ("The correct option is given by (C).", "G", 0),
        ("With h = 12 cm, the result is 26100 Pa. Answer: C.", "C", 1),
        ("With h = 12 cm, the result is 26100 Pa. Answer: C.", "H", 0),
        ("The mass is 20 g. Answer: (J).", "J", 1),
        ("I don't know.", "I", 0),
        ("It is unclear.", "I", 0),
        ("Answer: I don't know.", "I", 0),
        ("Answer: I think (B).", "B", 1),
        ("Answer: I", "I", 1),
        ("I", "I", 1),
        ("I.", "I", 1),
        ("Just guessing.", "J", 0),
        ("j", "J", 1),
    ],
)
def test_mmmu_eval_extracts_choice_labels(tmp_path, prediction, answer, expected):
    from mlx_vlm.evals.mmmu import MMMU_eval

    data = [{"prediction": prediction, "answer": answer}]
    MMMU_eval(data, str(tmp_path / "predictions.csv"))

    assert data[0]["score"] == expected
