import json
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

from app.artifacts.entity_blueprint import EntityBlueprint
from app.services.analytics.relationship_evidence import attach_relationship_keys
from app.services.cortex.cortex_response_parser import (
    CortexResponseParser,
    extract_ai_complete_value,
)


class CortexRepairReasoner:
    """
    Uses Snowflake Cortex to repair an invalid EntityBlueprint
    using validation failures and source evidence.
    """

    DEFAULT_MODEL = "claude-sonnet-4-6"

    def __init__(
        self,
        connection,
        model: str = DEFAULT_MODEL,
    ):
        self.connection = connection
        self.model = model
        self.gateway = SnowflakeExecutionGateway(connection) if connection is not None else None

    def repair_entity_blueprint(
        self,
        source_profile,
        business_ontology,
        entity_blueprint,
        validation_report,
    ) -> EntityBlueprint:

        prompt = self._build_prompt(
            source_profile=source_profile,
            business_ontology=business_ontology,
            entity_blueprint=entity_blueprint,
            validation_report=validation_report,
        )

        response_format = (
            self._entity_blueprint_schema()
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

        blueprint = EntityBlueprint.model_validate(result)
        return attach_relationship_keys(blueprint, source_profile)

    def _build_prompt(
        self,
        source_profile,
        business_ontology,
        entity_blueprint,
        validation_report,
    ) -> str:

        source_evidence = (
            source_profile.model_dump(
                mode="json"
            )
        )

        ontology_evidence = (
            business_ontology.model_dump(
                mode="json"
            )
        )

        current_blueprint = (
            entity_blueprint.model_dump(
                mode="json"
            )
        )

        validation_evidence = (
            validation_report.model_dump(
                mode="json"
            )
        )

        return f"""
You are the repair and reasoning engine of an autonomous
Snowflake analytics platform.

A previous modeling attempt produced an EntityBlueprint
that failed deterministic validation.

Your task is to produce a corrected EntityBlueprint.

The dataset may belong to ANY business domain.

Do NOT assume a predefined domain.

Do NOT use hardcoded entity vocabulary.

Use the source evidence as the authoritative structural
evidence.

The validation report identifies specific problems with the
previous proposal.

IMPORTANT RULES:

1. Correct only what is unsupported or invalid.

2. Reconsider the previous inference using the available
   source evidence.

3. Do not blindly preserve the previous blueprint.

4. Do not invent source tables.

5. Every entity must reference a real source table.

6. Every primary-key column must exist in its source table.

7. Do not assume a column is a primary key merely because
   its name resembles an identifier.

8. Every relationship must reference entities present in
   the repaired entity list.

9. Relationships must be supported by structural evidence.
10. For every relationship with an observable physical key mapping,
    include source_key and target_key using the exact source-column names.

10. entity_type is free-form and must describe the inferred
    business meaning without relying on a predefined enum.

11. Confidence must represent evidence strength.

12. Prefer removing an unsupported inference over inventing
    evidence.

13. Preserve valid portions of the previous blueprint when
    they remain supported.

14. Return ONLY the requested structured output.

SOURCE PROFILE:

{json.dumps(source_evidence, indent=2)}

BUSINESS ONTOLOGY:

{json.dumps(ontology_evidence, indent=2)}

PREVIOUS ENTITY BLUEPRINT:

{json.dumps(current_blueprint, indent=2)}

VALIDATION REPORT:

{json.dumps(validation_evidence, indent=2)}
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