import json
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

from app.artifacts.business_ontology import BusinessOntology
from app.services.cortex.cortex_response_parser import (
    CortexResponseParser,
    extract_ai_complete_value,
)


class CortexReasoner:
    """Executes governed reasoning through Snowflake Cortex AI_COMPLETE."""

    DEFAULT_MODEL = "claude-sonnet-4-6"

    def __init__(
        self,
        connection,
        model: str = DEFAULT_MODEL,
    ):
        self.connection = connection
        self.model = model
        self.gateway = SnowflakeExecutionGateway(connection) if connection is not None else None

    def infer_business_ontology(
        self,
        source_profile,
    ) -> BusinessOntology:

        prompt = self._build_prompt(
            source_profile
        )

        response_format = (
            self._business_ontology_schema()
        )

        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        result = gateway.execute(
            """
            SELECT AI_COMPLETE(
                model => %s, prompt => %s,
                model_parameters => PARSE_JSON(%s),
                response_format => PARSE_JSON(%s),
                show_details => TRUE, return_error_details => TRUE
            )
            """,
            params=(self.model, prompt, json.dumps({"temperature": 0, "max_tokens": 4096}), json.dumps(response_format)),
            allowed_statement_types={"SELECT"},
        )
        if not result.rows:
            raise ValueError("Cortex AI_COMPLETE returned no row")
        raw_result = extract_ai_complete_value(result.rows[0][0], context="Cortex AI_COMPLETE")

        # --------------------------------------------------
        # Cortex response normalization
        #
        # JSONDecodeError intentionally propagates unchanged.
        # Existing contract tests rely on malformed JSON being
        # distinguishable from other invalid Cortex responses.
        # --------------------------------------------------

        try:
            result = CortexResponseParser.parse(
                raw_result
            )

        except json.JSONDecodeError:
            raise

        except ValueError as exc:
            raise ValueError(
                "Cortex AI_COMPLETE returned an "
                f"invalid response: {exc}"
            ) from exc

        return BusinessOntology.model_validate(
            result
        )

    def _build_prompt(
        self,
        source_profile,
    ) -> str:

        evidence = source_profile.model_dump(
            mode="json"
        )

        return f"""
You are the business reasoning engine of an autonomous
Snowflake analytics platform.

Your task is to infer a business ontology from structural
evidence about an unknown dataset.

The dataset may belong to ANY domain.

Do NOT assume a domain.

Do NOT use a predefined vocabulary of entities.

Infer business concepts and processes only when supported
by the supplied evidence.

Important rules:

1. Treat table names and column names as evidence, not truth.
2. Do not invent entities that are unsupported.
3. Prefer conservative inference over hallucination.
4. A concept represents a meaningful business entity or
   business object represented by the data.
5. A process represents an interaction, transaction, workflow,
   or business activity supported by the available evidence.
6. Confidence must represent the strength of evidence.
7. If evidence is weak, use a lower confidence score.
8. Every process must reference concepts that exist in the
   concepts list.
9. Return only the requested structured output.

SOURCE EVIDENCE:

{json.dumps(evidence, indent=2)}
"""

    @staticmethod
    def _business_ontology_schema() -> dict:

        return {
            "type": "json",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "concepts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "name": {
                                    "type": "string"
                                },
                                "description": {
                                    "type": "string"
                                },
                                "confidence": {
                                    "type": "number"
                                },
                            },
                            "required": [
                                "name",
                                "description",
                                "confidence",
                            ],
                        },
                    },
                    "processes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "name": {
                                    "type": "string"
                                },
                                "description": {
                                    "type": "string"
                                },
                                "involved_entities": {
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
                                "description",
                                "involved_entities",
                                "confidence",
                            ],
                        },
                    },
                },
                "required": [
                    "concepts",
                    "processes",
                ],
            },
        }