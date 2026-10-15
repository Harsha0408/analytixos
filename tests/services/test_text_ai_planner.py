from app.services.kpi.text_ai_planner import TextAIPlanner


def test_parse_categories_from_double_encoded_json():
    raw = '"{\\"categories\\":[\\"billing_error\\",\\"fraud\\"]}"'
    assert TextAIPlanner._parse_categories(raw, max_categories=20) == [
        "billing_error",
        "fraud",
    ]


def test_parse_categories_from_json_embedded_in_decoded_string():
    raw = '"Here is the JSON: {\\"categories\\":[\\"billing_error\\",\\"fraud\\"]}"'
    assert TextAIPlanner._parse_categories(raw, max_categories=20) == [
        "billing_error",
        "fraud",
    ]
