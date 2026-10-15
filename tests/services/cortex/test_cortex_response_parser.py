import json

import pytest

from app.services.cortex.cortex_response_parser import (
    CortexResponseParser,
)


# ==========================================================
# NORMALIZED PAYLOAD
# ==========================================================


def make_payload():

    return {
        "concepts": [
            {
                "name": "review"
            }
        ]
    }


# ==========================================================
# DIRECT DICT
# ==========================================================


def test_parser_accepts_direct_dictionary():

    payload = make_payload()

    result = CortexResponseParser.parse(
        payload
    )

    assert result == payload


# ==========================================================
# JSON STRING
# ==========================================================


def test_parser_accepts_json_string():

    payload = make_payload()

    result = CortexResponseParser.parse(
        json.dumps(payload)
    )

    assert result == payload


# ==========================================================
# STRUCTURED OUTPUT DICT
# ==========================================================


def test_parser_extracts_structured_output_dict():

    payload = make_payload()

    response = {
        "structured_output": payload
    }

    result = CortexResponseParser.parse(
        response
    )

    assert result == payload


# ==========================================================
# STRUCTURED OUTPUT LIST
# ==========================================================


def test_parser_extracts_structured_output_list():

    payload = make_payload()

    response = {
        "structured_output": [
            payload
        ]
    }

    result = CortexResponseParser.parse(
        response
    )

    assert result == payload


# ==========================================================
# STRUCTURED OUTPUT + RAW MESSAGE
# ==========================================================


def test_parser_extracts_nested_raw_message():

    payload = make_payload()

    response = {
        "structured_output": [
            {
                "raw_message": payload,
                "type": "json",
            }
        ]
    }

    result = CortexResponseParser.parse(
        response
    )

    assert result == payload


# ==========================================================
# NESTED RAW MESSAGE AS STRING
# ==========================================================


def test_parser_extracts_string_raw_message():

    payload = make_payload()

    response = {
        "structured_output": [
            {
                "raw_message": json.dumps(
                    payload
                ),
                "type": "json",
            }
        ]
    }

    result = CortexResponseParser.parse(
        response
    )

    assert result == payload


# ==========================================================
# DIRECT RAW MESSAGE
# ==========================================================


def test_parser_extracts_direct_raw_message():

    payload = make_payload()

    response = {
        "raw_message": payload
    }

    result = CortexResponseParser.parse(
        response
    )

    assert result == payload


# ==========================================================
# DIRECT RAW MESSAGE STRING
# ==========================================================


def test_parser_extracts_string_direct_raw_message():

    payload = make_payload()

    response = {
        "raw_message": json.dumps(
            payload
        )
    }

    result = CortexResponseParser.parse(
        response
    )

    assert result == payload


# ==========================================================
# CHOICES / MESSAGES
# ==========================================================


def test_parser_extracts_choices_messages():

    payload = make_payload()

    response = {
        "choices": [
            {
                "messages": payload
            }
        ]
    }

    result = CortexResponseParser.parse(
        response
    )

    assert result == payload


# ==========================================================
# CHOICES / STRING MESSAGE
# ==========================================================


def test_parser_extracts_string_choices_messages():

    payload = make_payload()

    response = {
        "choices": [
            {
                "messages": json.dumps(
                    payload
                )
            }
        ]
    }

    result = CortexResponseParser.parse(
        response
    )

    assert result == payload


# ==========================================================
# EMPTY STRUCTURED OUTPUT
# ==========================================================


def test_parser_rejects_empty_structured_output():

    response = {
        "structured_output": []
    }

    with pytest.raises(
        ValueError,
        match="empty.*structured_output",
    ):

        CortexResponseParser.parse(
            response
        )


# ==========================================================
# INVALID TOP LEVEL
# ==========================================================


def test_parser_rejects_non_dictionary():

    with pytest.raises(
        ValueError,
        match="must be a dictionary",
    ):

        CortexResponseParser.parse(
            []
        )


# ==========================================================
# UNKNOWN RESPONSE
# ==========================================================


def test_parser_rejects_unknown_response():

    with pytest.raises(
        ValueError,
        match="Unable to extract",
    ):

        CortexResponseParser.parse(
            {
                "usage": {}
            }
        )