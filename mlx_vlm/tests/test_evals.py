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


def test_ocrbench_hme100k_ignores_latex_token_spacing():
    from mlx_vlm.evals.ocrbench import evaluate_answer

    references = ["y _ { 2 } = - 1\n", "y_2 = - 1\n"]

    assert evaluate_answer("y_{2}=-1", references, "HME100k")
    assert not evaluate_answer("Y_{2}=-1", references, "HME100k")


@pytest.mark.parametrize(
    "separator, expected",
    [(" ", True), ("\n", True), ("\t", False), ("\u00a0", False), ("\r\n", False)],
)
def test_ocrbench_hme100k_internal_whitespace(separator, expected):
    from mlx_vlm.evals.ocrbench import evaluate_answer

    formula = f"x{separator}+1"
    assert evaluate_answer(formula, ["x+1"], "HME100k") is expected
    assert evaluate_answer("x+1", [formula], "HME100k") is expected


def test_ocrbench_newlines_in_prediction_count_as_spaces():
    from mlx_vlm.evals.ocrbench import evaluate_answer

    assert evaluate_answer("Total\nAmount", ["total amount"], "SROIE")


def test_ocrbench_reports_scores_per_question_type(tmp_path, monkeypatch):
    import json

    from PIL import Image

    from mlx_vlm.evals import ocrbench

    sample = {
        "dataset": "HME100k",
        "question": "Please write out the expression of the formula in the image using LaTeX format.",
        "question_type": "Handwritten Mathematical Expression Recognition",
        "answer": ["x ^ { 2 }\n"],
        "image": Image.new("RGB", (8, 8)),
    }
    monkeypatch.setattr(ocrbench, "load_dataset", lambda *a, **k: [sample])
    monkeypatch.setattr(ocrbench, "load", lambda *a, **k: (None, None))
    monkeypatch.setattr(ocrbench, "inference", lambda *a, **k: "x^{2}")
    monkeypatch.setattr(
        sys,
        "argv",
        ["ocrbench", "--model", "m", "--output-dir", str(tmp_path)],
    )

    ocrbench.main()

    (summary_file,) = tmp_path.glob("*.json")
    summary = json.loads(summary_file.read_text())
    assert summary["correct"] == 1
    assert summary["category_scores"] == {
        "Handwritten Mathematical Expression Recognition": {"correct": 1, "total": 1}
    }
