import json

from app.services.cortex.cortex_ai_client import CortexAIClient
from app.services.security.snowflake_execution_gateway import SQLExecutionResult


class RecordingGateway:
    def __init__(self, row):
        self.calls = []
        self.row = row

    def execute(self, sql, **kwargs):
        self.calls.append((sql, kwargs))
        return SQLExecutionResult(
            query_id="cortex-response-test",
            rows=[(self.row,)],
            columns=["AI_COMPLETE"],
            rowcount=1,
            duration_ms=1.0,
        )


def test_raw_json_schema_is_wrapped_in_cortex_response_format_contract():
    schema = {
        "type": "object",
        "properties": {"keep": {"type": "array", "items": {"type": "string"}}},
        "required": ["keep"],
    }
    gateway = RecordingGateway('{"value":{"keep":["Total Records"]},"details":{"completion_tokens":12}}')
    client = CortexAIClient(object(), "test-model", gateway=gateway)
    result = client.complete("Return the shortlist", schema, max_tokens=200)

    assert result == {"keep": ["Total Records"]}
    bound_format = json.loads(gateway.calls[0][1]["params"][3])
    assert bound_format == {"type": "json", "schema": schema}


def test_already_wrapped_cortex_json_schema_is_not_double_wrapped():
    wrapped = {
        "type": "json",
        "schema": {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        },
    }
    gateway = RecordingGateway('{"value":{"ok":true}}')
    client = CortexAIClient(object(), "test-model", gateway=gateway)
    assert client.complete("return JSON", wrapped) == {"ok": True}
    assert json.loads(gateway.calls[0][1]["params"][3]) == wrapped


def test_structured_output_envelope_is_unwrapped_to_application_payload():
    envelope = {
        "value": {
            "structured_output": [
                {"raw_message": '{"scores": []}', "type": "json"}
            ]
        },
        "details": {"completion_tokens": 21},
    }
    gateway = RecordingGateway(json.dumps(envelope))
    client = CortexAIClient(object(), "test-model", gateway=gateway)
    assert client.complete("return scores", {"type": "object", "properties": {"scores": {"type": "array"}}}) == {"scores": []}
