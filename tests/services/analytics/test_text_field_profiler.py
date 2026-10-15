from types import SimpleNamespace

from app.services.analytics.text_field_profiler import TextFieldProfiler


def test_narrative_detection_uses_observed_value_shape_not_column_name():
    column = SimpleNamespace(
        name="memo_payload",
        data_type="object",
        sample_values=[
            "Customer was charged twice for the same purchase",
            "Payment failed but the balance was still deducted",
            "Please review this transaction and return the pending refund",
            "I do not recognize this payment on my statement",
        ],
    )
    evidence = TextFieldProfiler.inspect(column)
    assert evidence.is_text
    assert evidence.is_narrative
    assert "narrative" in evidence.reason.lower() or "prose" in evidence.reason.lower()


def test_short_categorical_values_are_text_but_not_narrative():
    column = SimpleNamespace(
        name="arbitrary_dimension",
        data_type="object",
        sample_values=["SUCCESS", "FAILED", "SUCCESS", "PENDING", "FAILED"],
    )
    evidence = TextFieldProfiler.inspect(column)
    assert evidence.is_text
    assert not evidence.is_narrative


def test_empty_samples_do_not_infer_narrative_from_a_column_name():
    column = SimpleNamespace(name="description", data_type="VARCHAR", sample_values=[])
    evidence = TextFieldProfiler.inspect(column)
    assert evidence.is_text
    assert not evidence.is_narrative
