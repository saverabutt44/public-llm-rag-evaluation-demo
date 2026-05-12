from src.dataset_tools import QaExample, train_eval_split, validate_examples


def test_validate_examples_flags_short_fields() -> None:
    examples = [
        QaExample(question="short", answer="also short"),
        QaExample(question="This question is long enough.", answer="This answer is definitely long enough for validation."),
    ]

    issues = validate_examples(examples)

    assert len(issues) == 2
    assert "question is too short" in issues[0]


def test_train_eval_split_preserves_all_rows() -> None:
    examples = [
        QaExample(question=f"Question {idx} is long enough.", answer=f"Answer {idx} is also long enough for evaluation handling.")
        for idx in range(10)
    ]

    train_set, eval_set = train_eval_split(examples, eval_ratio=0.2, seed=7)

    assert len(train_set) + len(eval_set) == len(examples)
    assert len(train_set) == 8
    assert len(eval_set) == 2

