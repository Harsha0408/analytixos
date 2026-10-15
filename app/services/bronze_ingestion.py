from pathlib import Path
import re

import pandas as pd


class BronzeIngestionService:
    """Reads and normalizes supported user-uploaded files."""

    _INVALID_COLUMN_CHARS = re.compile(r"[^A-Z0-9_$]+")
    _MULTIPLE_UNDERSCORES = re.compile(r"_+")
    _MAX_IDENTIFIER_LENGTH = 255
    _INTERNAL_COLUMN_NAMES = {
        "ROW_HASH",
        "_BATCH_ID",
        "_INGESTED_AT",
    }

    SUPPORTED_SUFFIXES = {
        ".csv",
        ".xlsx",
    }

    # Unambiguous formats only.
    #
    # MM-DD / MM/DD is accepted only when the first component
    # cannot be interpreted as a day (e.g. 08-24-2026).
    #
    # DD-MM / DD/MM is accepted only when the second component
    # cannot be interpreted as a month (e.g. 25-08-2026).
    #
    # ISO YYYY-MM-DD / YYYY/MM/DD is always unambiguous.
    DATE_FORMATS = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m-%d-%Y",
        "%m/%d/%Y",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%m-%d-%Y %H:%M:%S",
        "%m/%d/%Y %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
    ]

    def read_file(
        self,
        file_path: Path,
    ) -> pd.DataFrame:

        suffix = file_path.suffix.lower()

        if suffix == ".csv":
            dataframe = pd.read_csv(file_path)

        elif suffix == ".xlsx":
            dataframe = pd.read_excel(file_path)

        else:
            raise ValueError(
                f"Unsupported file type: {suffix}"
            )

        dataframe = self._normalize_column_names(dataframe)
        return self._normalize_dates(dataframe)

    # ==========================================================
    # COLUMN NAME NORMALIZATION
    # ==========================================================

    def _normalize_column_names(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Convert arbitrary user-provided column headers into stable,
        unquoted Snowflake-compatible identifiers.

        The transformation is deterministic and data-independent:

            trim whitespace
            -> uppercase
            -> replace invalid characters with underscores
            -> collapse repeated underscores
            -> prefix leading digits
            -> provide a fallback for empty names
            -> resolve collisions with deterministic numeric suffixes

        The original-to-canonical mapping is retained in DataFrame attrs
        so the UI or later metadata layers can display original headers.
        """

        dataframe = dataframe.copy()

        mapping: dict[str, str] = {}
        used: set[str] = set()
        canonical_columns: list[str] = []

        for original in dataframe.columns:
            original_name = str(original)
            base = self._canonicalize_column_name(original_name)

            # Avoid collisions with existing/internal columns and with
            # another source column that canonicalizes to the same name.
            candidate = base
            suffix = 2

            while candidate in used or candidate in self._INTERNAL_COLUMN_NAMES:
                suffix_text = f"_{suffix}"
                candidate = (
                    f"{base[:self._MAX_IDENTIFIER_LENGTH - len(suffix_text)]}"
                    f"{suffix_text}"
                )
                suffix += 1

            used.add(candidate)
            canonical_columns.append(candidate)

            # Multiple source headers can have the same display text.
            # Keep the first mapping while the physical column names remain
            # unique and deterministic.
            mapping.setdefault(original_name, candidate)

        dataframe.columns = canonical_columns
        dataframe.attrs["column_name_mapping"] = mapping
        dataframe.attrs["original_columns"] = [
            str(column)
            for column in mapping.keys()
        ]
        dataframe.attrs["canonical_columns"] = canonical_columns

        return dataframe

    @classmethod
    def _canonicalize_column_name(
        cls,
        column_name: str,
    ) -> str:
        """Return one deterministic Snowflake-safe canonical column name."""

        normalized = column_name.strip().upper()
        normalized = cls._INVALID_COLUMN_CHARS.sub("_", normalized)
        normalized = cls._MULTIPLE_UNDERSCORES.sub("_", normalized)
        normalized = normalized.strip("_")

        if not normalized:
            normalized = "COLUMN"

        if normalized[0].isdigit():
            normalized = f"COLUMN_{normalized}"

        return normalized[:cls._MAX_IDENTIFIER_LENGTH]

    # ==========================================================
    # DATE NORMALIZATION
    # ==========================================================

    def _normalize_dates(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Normalize date-like columns into pandas datetime values.

        Supported:

            MM-DD-YYYY
            MM/DD/YYYY
            YYYY-MM-DD
            YYYY/MM/DD
            DD-MM-YYYY
            DD/MM/YYYY

        Timestamp variants are also supported.

        Ambiguous dates such as:

            01-02-2026
            01/02/2026

        are deliberately NOT converted because they could mean
        either January 2 or February 1.

        Columns that do not contain sufficient date evidence
        remain unchanged.
        """

        dataframe = dataframe.copy()

        for column in dataframe.columns:

            series = dataframe[column]

            if pd.api.types.is_datetime64_any_dtype(series):
                continue

            if not self._looks_like_date_column(series):
                continue

            parsed = self._parse_date_series(series)

            if parsed is not None:
                dataframe[column] = parsed

        return dataframe

    # ==========================================================
    # DATE DETECTION
    # ==========================================================

    def _looks_like_date_column(
        self,
        series: pd.Series,
    ) -> bool:
        """
        Determine whether a column contains sufficient
        unambiguous date-like evidence.
        """

        values = (
            series
            .dropna()
            .astype(str)
            .str.strip()
        )

        if values.empty:
            return False

        # Never interpret numeric columns as dates.
        if pd.api.types.is_numeric_dtype(series):
            return False

        sample = values.head(100)

        date_like_count = sum(
            self._parse_single_value(value) is not None
            for value in sample
        )

        return (
            date_like_count / len(sample)
            >= 0.8
        )

    # ==========================================================
    # SERIES PARSING
    # ==========================================================

    def _parse_date_series(
        self,
        series: pd.Series,
    ) -> pd.Series | None:
        """
        Parse a date-like series using explicit formats.

        If any non-null value cannot be safely parsed,
        the original column is preserved rather than partially
        converting the column and silently losing information.
        """

        parsed = pd.Series(
            pd.NaT,
            index=series.index,
            dtype="datetime64[ns]",
        )

        non_null = series.notna()

        for index in series.index:

            if not non_null.loc[index]:
                continue

            value = str(series.loc[index]).strip()

            parsed_value = self._parse_single_value(value)

            if parsed_value is None:
                # Includes ambiguous dates.
                return None

            parsed.loc[index] = parsed_value

        return parsed

    # ==========================================================
    # SINGLE VALUE PARSING
    # ==========================================================

    def _parse_single_value(
        self,
        value: str,
    ):
        """
        Parse one value using explicit, unambiguous formats.

        Ambiguous DD/MM vs MM/DD values are rejected.
        """

        value = value.strip()

        # ------------------------------------------------------
        # ISO formats are always unambiguous.
        # ------------------------------------------------------

        if len(value) >= 10:

            if value[4] in "-/" and value[7] in "-/":

                for date_format in (
                    "%Y-%m-%d",
                    "%Y/%m/%d",
                    "%Y-%m-%d %H:%M:%S",
                    "%Y/%m/%d %H:%M:%S",
                ):
                    parsed = pd.to_datetime(
                        value,
                        format=date_format,
                        errors="coerce",
                    )

                    if pd.notna(parsed):
                        return parsed

        # ------------------------------------------------------
        # Determine whether this is a slash/dash date.
        # ------------------------------------------------------

        parts = value.split(" ")

        date_part = parts[0]

        separator = None

        if "-" in date_part:
            separator = "-"

        elif "/" in date_part:
            separator = "/"

        if separator is None:
            return None

        date_components = date_part.split(separator)

        if len(date_components) != 3:
            return None

        first, second, third = date_components

        try:
            first = int(first)
            second = int(second)
            third = int(third)
        except ValueError:
            return None

        # ------------------------------------------------------
        # Only support four-digit years for non-ISO formats.
        # ------------------------------------------------------

        if len(date_components[2]) != 4:
            return None

        year = third

        # ------------------------------------------------------
        # MM-DD-YYYY / MM/DD/YYYY
        #
        # Safe only when first > 12, impossible for MM.
        # Therefore:
        #
        # 08-24-2026 → MM-DD
        #
        # 01-02-2026 → ambiguous → reject
        # ------------------------------------------------------

        if first <= 12 and second > 12:
            date_format = (
                "%m-%d-%Y"
                if separator == "-"
                else "%m/%d/%Y"
            )

            parsed = pd.to_datetime(
                value,
                format=date_format,
                errors="coerce",
            )

            if pd.notna(parsed):
                return parsed

            # Timestamp variant
            if len(parts) == 2:
                timestamp_format = (
                    "%m-%d-%Y %H:%M:%S"
                    if separator == "-"
                    else "%m/%d/%Y %H:%M:%S"
                )

                parsed = pd.to_datetime(
                    value,
                    format=timestamp_format,
                    errors="coerce",
                )

                if pd.notna(parsed):
                    return parsed

        # ------------------------------------------------------
        # DD-MM-YYYY / DD/MM/YYYY
        #
        # Safe only when first > 12.
        #
        # 25-08-2026 → DD-MM
        #
        # 01-02-2026 → ambiguous → reject
        # ------------------------------------------------------

        if first > 12 and second <= 12:
            date_format = (
                "%d-%m-%Y"
                if separator == "-"
                else "%d/%m/%Y"
            )

            parsed = pd.to_datetime(
                value,
                format=date_format,
                errors="coerce",
            )

            if pd.notna(parsed):
                return parsed

            if len(parts) == 2:
                timestamp_format = (
                    "%d-%m-%Y %H:%M:%S"
                    if separator == "-"
                    else "%d/%m/%Y %H:%M:%S"
                )

                parsed = pd.to_datetime(
                    value,
                    format=timestamp_format,
                    errors="coerce",
                )

                if pd.notna(parsed):
                    return parsed

        # ------------------------------------------------------
        # Both first and second <= 12 means ambiguous.
        # Do NOT guess.
        # ------------------------------------------------------

        return None