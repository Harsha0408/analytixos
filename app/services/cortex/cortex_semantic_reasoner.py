from __future__ import annotations

import json
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

from app.artifacts.semantic_model import (
    SemanticModel,
)
from app.services.cortex.cortex_response_parser import (
    CortexResponseParser,
    extract_ai_complete_value,
)


class CortexSemanticReasoner:
    DEFAULT_MODEL = "claude-sonnet-4-6"
    """
    Uses Snowflake Cortex to discover a semantic model from
    supplied analytical evidence.

    Cortex proposes semantic meaning.

    This reasoner does not:
        - execute analytical SQL
        - invent physical tables
        - invent physical columns
        - modify the mart plan
        - validate whether proposed fields exist

    Deterministic validation is handled separately.
    """

    def __init__(
        self,
        connection,
        model: str = DEFAULT_MODEL,
    ):
        self.connection = connection
        self.model = model
        self.gateway = SnowflakeExecutionGateway(connection) if connection is not None else None

    # ==========================================================
    # SEMANTIC MODEL INFERENCE
    # ==========================================================

    def infer_semantic_model(
        self,
        business_ontology,
        entity_blueprint,
        mart_plan,
        kpi_catalog,
    ) -> SemanticModel:

        # ------------------------------------------------------
        # Required artifact checks
        # ------------------------------------------------------

        if business_ontology is None:
            raise ValueError(
                "Semantic reasoning requires a business ontology"
            )

        if entity_blueprint is None:
            raise ValueError(
                "Semantic reasoning requires an entity blueprint"
            )

        if mart_plan is None:
            raise ValueError(
                "Semantic reasoning requires a mart plan"
            )

        if kpi_catalog is None:
            raise ValueError(
                "Semantic reasoning requires a KPI catalog"
            )

        # ------------------------------------------------------
        # Convert artifacts into evidence
        # ------------------------------------------------------

        ontology_evidence = (
            business_ontology.model_dump(
                mode="json"
            )
        )

        entity_evidence = (
            entity_blueprint.model_dump(
                mode="json"
            )
        )

        mart_evidence = (
            mart_plan.model_dump(
                mode="json"
            )
        )

        kpi_evidence = (
            kpi_catalog.model_dump(
                mode="json"
            )
        )

        # ------------------------------------------------------
        # Build reasoning prompt
        # ------------------------------------------------------

        prompt = self._build_prompt(
            ontology_evidence,
            entity_evidence,
            mart_evidence,
            kpi_evidence,
        )

        # ------------------------------------------------------
        # Execute Cortex
        # ------------------------------------------------------

        response = self._execute_cortex(
            prompt
        )

        # ------------------------------------------------------
        # Normalize Cortex response
        #
        # The shared parser handles the different Cortex
        # response envelopes.
        # ------------------------------------------------------

        try:

            parsed_response = (
                CortexResponseParser.parse(
                    response
                )
            )

        except ValueError as exc:

            message = str(exc)

            # --------------------------------------------------
            # Preserve semantic-reasoner contract errors
            # --------------------------------------------------

            if (
                "Unable to extract structured payload"
                in message
            ):
                raise ValueError(
                    "Cortex response does not contain "
                    "'structured_output'"
                ) from exc

            if (
                "empty structured_output"
                in message
            ):
                raise ValueError(
                    "Cortex structured output must be "
                    "an object"
                ) from exc

            raise

        # ------------------------------------------------------
        # Validate semantic artifact
        # ------------------------------------------------------

        try:

            return SemanticModel.model_validate(
                parsed_response
            )

        except Exception as exc:

            raise ValueError(
                "Invalid semantic model returned by Cortex"
            ) from exc

    # ==========================================================
    # CORTEX EXECUTION
    # ==========================================================

    def _execute_cortex(
        self,
        prompt: str,
    ):
        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        response_format = json.dumps({
            "type": "json",
            "schema": self._semantic_model_schema(),
        })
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
                response_format,
            ),
            allowed_statement_types={"SELECT"},
        )
        if not result.rows:
            raise ValueError("Cortex returned no semantic model response")
        return extract_ai_complete_value(
            result.rows[0][0],
            context="Cortex semantic AI_COMPLETE",
        )

    # ==========================================================
    # PROMPT
    # ==========================================================

    @staticmethod
    def _build_prompt(
        ontology_evidence,
        entity_evidence,
        mart_evidence,
        kpi_evidence,
    ) -> str:

        return f"""
You are the semantic modeling engine of an autonomous
Snowflake analytics platform.

Your task is to construct a semantic model for an UNKNOWN
business domain using only the supplied analytical evidence.

The dataset may belong to ANY domain.

Do not assume a specific industry or business domain.

Do not use a predefined business vocabulary.

The semantic model must be grounded entirely in the supplied
business ontology, entity blueprint, mart plan, and KPI catalog.

Your output must contain:

1. Semantic entities

A semantic entity represents an analytically meaningful object
that is backed by an actual mart object.

Each entity must identify:
- semantic name
- physical mart table
- useful analytical dimensions

Every dimension must reference an actual column on that table.

2. Semantic metrics

Metrics should represent meaningful analytical measures supported
by the supplied KPI catalog.

Prefer validated KPI definitions rather than inventing new
measure definitions.

Metric expressions must reference only available analytical
fields.

3. Semantic relationships

Relationships should represent valid analytical joins between
semantic entities.

Only use relationships supported by the mart plan.

Do not invent join keys.

IMPORTANT RULES:

1. Never invent a physical table.

2. Never invent a physical column.

3. Every semantic entity table must exist in the mart plan.

4. Every semantic dimension column must exist on its entity table.

5. Every semantic metric must be supported by the KPI catalog
   or by an explicitly supplied analytical expression.

6. Do not create metrics merely because they are common in
   business analytics.

7. Do not create dimensions merely because their names sound
   useful.

8. Do not invent relationships.

9. Use only relationships declared in the mart plan. If the mart plan has
   no physical relationships, return an empty relationships array.

9a. Logical entities that share the same physical mart object are aliases or
    views of columns on that object, not a reason to create a self-join.

9b. Do not copy conceptual/entity-blueprint relationships into the semantic
    model unless the MartPlan declares a matching physical relationship.

9c. If a logical identifier contains spaces, quote it as one identifier in any
    join expression. Prefer declared object names and declared join keys.

10. Semantic names may differ from physical names when the
    supplied business evidence supports that interpretation.

11. Do not change the physical mart structure.

12. Do not generate SQL statements.

13. Expressions must remain analytical expressions only.

14. Prefer a smaller grounded semantic model over a large
    speculative one.

15. Do not generate entities that have no analytical purpose.

16. Do not generate metrics that are computationally unsupported.

17. Do not generate duplicate metrics.

18. Return ONLY the requested structured output.

BUSINESS ONTOLOGY:

{json.dumps(
    ontology_evidence,
    indent=2,
)}

ENTITY BLUEPRINT:

{json.dumps(
    entity_evidence,
    indent=2,
)}

MART PLAN:

{json.dumps(
    mart_evidence,
    indent=2,
)}

KPI CATALOG:

{json.dumps(
    kpi_evidence,
    indent=2,
)}
"""

    # ==========================================================
    # CORTEX RESPONSE SCHEMA
    # ==========================================================

    @staticmethod
    def _semantic_model_schema() -> dict:

        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {

                "name": {
                    "type": "string",
                },

                "description": {
                    "type": "string",
                },

                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {

                            "name": {
                                "type": "string",
                            },

                            "table": {
                                "type": "string",
                            },

                            "dimensions": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {

                                        "name": {
                                            "type": "string",
                                        },

                                        "column": {
                                            "type": "string",
                                        },

                                    },
                                    "required": [
                                        "name",
                                        "column",
                                    ],
                                },
                            },

                        },
                        "required": [
                            "name",
                            "table",
                            "dimensions",
                        ],
                    },
                },

                "metrics": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {

                            "name": {
                                "type": "string",
                            },

                            "description": {
                                "type": "string",
                            },

                            "expression": {
                                "type": "string",
                            },

                        },
                        "required": [
                            "name",
                            "description",
                            "expression",
                        ],
                    },
                },

                "relationships": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {

                            "left_entity": {
                                "type": "string",
                            },

                            "right_entity": {
                                "type": "string",
                            },

                            "join_expression": {
                                "type": "string",
                            },

                        },
                        "required": [
                            "left_entity",
                            "right_entity",
                            "join_expression",
                        ],
                    },
                },

            },

            "required": [
                "name",
                "description",
                "entities",
                "metrics",
                "relationships",
            ],
        }
