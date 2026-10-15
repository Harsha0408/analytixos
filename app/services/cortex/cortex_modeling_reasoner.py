import json
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

from app.artifacts.entity_blueprint import EntityBlueprint
from app.services.analytics.relationship_evidence import attach_relationship_keys
from app.services.cortex.cortex_response_parser import (
    CortexResponseParser,
    extract_ai_complete_value,
)


class CortexModelingReasoner:
    """Uses Snowflake Cortex to infer a domain-agnostic entity model."""

    DEFAULT_MODEL = "claude-sonnet-4-6"

    def __init__(
        self,
        connection,
        model: str = DEFAULT_MODEL,
    ):
        self.connection = connection
        self.model = model
        self.gateway = SnowflakeExecutionGateway(connection) if connection is not None else None

    def infer_entity_blueprint(
        self,
        source_profile,
        business_ontology,
    ) -> EntityBlueprint:
        prompt = self._build_prompt(
            source_profile,
            business_ontology,
        )

        response_format = self._entity_blueprint_schema()

        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        result = gateway.execute(
            """
            SELECT AI_COMPLETE(
                model => %s,
                prompt => %s,
                model_parameters => PARSE_JSON(%s),
                response_format => PARSE_JSON(%s),
                show_details => TRUE,
                return_error_details => TRUE
            )
            """,
            params=(
                self.model,
                prompt,
                json.dumps({"temperature": 0, "max_tokens": 4096}),
                json.dumps(response_format),
            ),
            allowed_statement_types={"SELECT"},
        )
        if not result.rows:
            raise ValueError("Cortex AI_COMPLETE returned no row")
        raw_result = extract_ai_complete_value(
            result.rows[0][0],
            context="Cortex AI_COMPLETE",
        )

        result = CortexResponseParser.parse(
            raw_result
        )

        blueprint = EntityBlueprint.model_validate(result)
        return attach_relationship_keys(blueprint, source_profile)

    def _build_prompt(
        self,
        source_profile,
        business_ontology,
    ) -> str:
        source_evidence = source_profile.model_dump(
            mode="json"
        )

        ontology_evidence = business_ontology.model_dump(
            mode="json"
        )

        return f"""
You are the schema modeling engine of an autonomous
Snowflake analytics platform.

Your task is to infer a domain-agnostic analytical entity
model from structural data evidence and an inferred business
ontology.

The dataset may belong to ANY business domain.

Do NOT assume a specific industry or business domain.

Do NOT use a predefined entity vocabulary.

Infer entities and relationships from the evidence.

IMPORTANT RULES:

1. Treat source table names and column names as evidence,
   not truth.

2. Do not invent entities that are unsupported by the
   source evidence.

3. Every entity must map to a real source table.

4. Infer the most likely primary key or composite primary key
   using the available structural evidence.

5. Do not assume that a column ending in "_id" is automatically
   a primary key.

6. Relationships must be supported by the source evidence
   and business ontology.

7. Do not create relationships merely because two names look
   similar.

8. Entity names should represent meaningful business objects.

9. entity_type must describe the inferred entity without being
   restricted to a predefined vocabulary.

10. Confidence must represent the strength of the evidence.

11. Prefer conservative inference over hallucination.

12. If a relationship cannot be established with reasonable
    evidence, do not create it.

13. Every relationship must reference entities that exist in
    the entities list.

14. Return only the requested structured output.

SOURCE PROFILE:

{json.dumps(source_evidence, indent=2)}

BUSINESS ONTOLOGY:

{json.dumps(ontology_evidence, indent=2)}
"""

    @staticmethod
    def _entity_blueprint_schema() -> dict:
        return {
            "type": "json",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "entities": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "name": {
                                    "type": "string"
                                },
                                "source_table": {
                                    "type": "string"
                                },
                                "entity_type": {
                                    "type": "string"
                                },
                                "primary_keys": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    },
                                },
                                "confidence": {
                                    "type": "number"
                                },
                            },
                            "required": [
                                "name",
                                "source_table",
                                "entity_type",
                                "primary_keys",
                                "confidence",
                            ],
                        },
                    },
                    "relationships": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "source_entity": {
                                    "type": "string"
                                },
                                "target_entity": {
                                    "type": "string"
                                },
                                "relationship_type": {
                                    "type": "string",
                                    "enum": [
                                        "one_to_one",
                                        "one_to_many",
                                        "many_to_one",
                                        "many_to_many",
                                    ],
                                },
                                "source_key": {
                                    "type": "array", "items": {"type": "string"}
                                },
                                "target_key": {
                                    "type": "array", "items": {"type": "string"}
                                },
                                "confidence": {
                                    "type": "number"
                                },
                            },
                            "required": [
                                "source_entity",
                                "target_entity",
                                "relationship_type",
                                "confidence",
                            ],
                        },
                    },
                },
                "required": [
                    "entities",
                    "relationships",
                ],
            },
        }

    @staticmethod
    def _parse_response(raw_result) -> dict:
        if isinstance(raw_result, str):
            raw_result = json.loads(raw_result)

        if not isinstance(raw_result, dict):
            raise ValueError(
                "Cortex AI_COMPLETE returned an invalid response"
            )

        if "structured_output" in raw_result:
            structured = raw_result["structured_output"]

            if isinstance(structured, list):
                if not structured:
                    raise ValueError(
                        "Cortex returned an empty structured_output"
                    )

                structured = structured[0]

            if isinstance(structured, dict):
                if "raw_message" in structured:
                    result = structured["raw_message"]

                    if isinstance(result, str):
                        result = json.loads(result)

                    if isinstance(result, dict):
                        return result

                return structured

        if "raw_message" in raw_result:
            result = raw_result["raw_message"]

            if isinstance(result, str):
                result = json.loads(result)

            if isinstance(result, dict):
                return result

        if "choices" in raw_result:
            choices = raw_result["choices"]

            if choices:
                message = choices[0].get("messages")

                if isinstance(message, str):
                    return json.loads(message)

                if isinstance(message, dict):
                    return message

        raise ValueError(
            "Unable to extract structured EntityBlueprint "
            "from Cortex response"
        )