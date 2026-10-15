import json


class CortexResponseParser:
    """
    Normalizes response payloads returned by Snowflake Cortex.

    Supported response shapes:

    1. Already-normalized dictionary
    2. JSON string containing a normalized dictionary
    3. structured_output as a dictionary
    4. structured_output as a list
    5. structured_output containing raw_message
    6. Direct raw_message
    7. choices/messages response

    Unknown response shapes are rejected.
    """

    @staticmethod
    def parse(raw_result) -> dict:

        # ==================================================
        # JSON STRING
        # ==================================================

        if isinstance(raw_result, str):

            raw_result = json.loads(
                raw_result
            )

        # ==================================================
        # TOP-LEVEL RESPONSE MUST BE A DICTIONARY
        # ==================================================

        if not isinstance(
            raw_result,
            dict,
        ):

            raise ValueError(
                "Cortex response must be a dictionary"
            )

        # ==================================================
        # ALREADY-NORMALIZED PAYLOAD
        # ==================================================
        normalized_keys = {
            "concepts",
            "processes",
            "entities",
            "relationships",
            "metrics"
        }
        if ( 
            "structured_output" not in raw_result
            and "raw_message" not in raw_result
            and "choices" not in raw_result
            and normalized_keys.intersection(
                raw_result.keys()
            )
        ):
            return raw_result

        # ==================================================
        # STRUCTURED OUTPUT
        # ==================================================

        if "structured_output" in raw_result:

            structured = (
                raw_result[
                    "structured_output"
                ]
            )

            # ----------------------------------------------
            # structured_output as list
            # ----------------------------------------------

            if isinstance(
                structured,
                list,
            ):

                if not structured:

                    raise ValueError(
                        "Cortex returned an empty "
                        "structured_output"
                    )

                structured = structured[0]

            # ----------------------------------------------
            # structured_output must now be dict
            # ----------------------------------------------

            if isinstance(
                structured,
                dict,
            ):

                # ------------------------------------------
                # Nested raw_message
                # ------------------------------------------

                if "raw_message" in structured:

                    result = (
                        structured[
                            "raw_message"
                        ]
                    )

                    if isinstance(
                        result,
                        str,
                    ):

                        result = json.loads(
                            result
                        )

                    if isinstance(
                        result,
                        dict,
                    ):

                        return result

                    raise ValueError(
                        "Cortex raw_message "
                        "must be an object"
                    )

                # ------------------------------------------
                # Already normalized structured output
                # ------------------------------------------

                return structured

            raise ValueError(
                "Cortex structured_output "
                "must be an object"
            )

        # ==================================================
        # DIRECT RAW MESSAGE
        # ==================================================

        if "raw_message" in raw_result:

            result = (
                raw_result[
                    "raw_message"
                ]
            )

            if isinstance(
                result,
                str,
            ):

                result = json.loads(
                    result
                )

            if isinstance(
                result,
                dict,
            ):

                return result

            raise ValueError(
                "Cortex raw_message "
                "must be an object"
            )

        # ==================================================
        # ALTERNATIVE CHOICES / MESSAGES RESPONSE
        # ==================================================

        if "choices" in raw_result:

            choices = (
                raw_result[
                    "choices"
                ]
            )

            if choices:

                message = (
                    choices[0].get(
                        "messages"
                    )
                )

                if isinstance(
                    message,
                    str,
                ):

                    message = json.loads(
                        message
                    )

                if isinstance(
                    message,
                    dict,
                ):

                    return message

        # ==================================================
        # NOTHING RECOGNIZED
        # ==================================================

        raise ValueError(
            "Unable to extract structured "
            "payload from Cortex response"
        )

def extract_ai_complete_value(raw_result, context: str = "Cortex AI_COMPLETE"):
    """Return the value from AI_COMPLETE show_details/error-details envelopes."""
    if raw_result is None:
        raise ValueError(f"{context} returned NULL")

    if isinstance(raw_result, bytes):
        raw_result = raw_result.decode("utf-8")

    if isinstance(raw_result, str):
        text = raw_result.strip()
        if not text:
            raise ValueError(f"{context} returned an empty response")
        try:
            raw_result = json.loads(text)
        except json.JSONDecodeError:
            return raw_result

    if isinstance(raw_result, dict):
        error = raw_result.get("error")
        if error:
            raise ValueError(f"{context} failed: {error}")
        if "value" in raw_result:
            return raw_result["value"]

    return raw_result
