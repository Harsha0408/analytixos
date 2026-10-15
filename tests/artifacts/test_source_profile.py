import pytest
from pydantic import ValidationError

from app.artifacts.source_profile import (
    ColumnProfile,
    SourceProfile,
    TableProfile,
)


def valid_source_profile():
    return SourceProfile(
        source_type="csv",
        tables=[
            TableProfile(
                name="customers",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name="customer_id",
                        data_type="INTEGER",
                        nullable=False,
                        null_count=0,
                    )
                ],
            )
        ],
    )


def test_valid_source_profile():
    profile = valid_source_profile()

    assert profile.source_type == "csv"
    assert profile.tables[0].name == "customers"


def test_missing_source_type_rejected():
    with pytest.raises(ValidationError):
        SourceProfile(
            tables=[
                TableProfile(
                    name="customers",
                    row_count=100,
                    columns=[
                        ColumnProfile(
                            name="customer_id",
                            data_type="INTEGER",
                            nullable=False,
                            null_count=0,
                        )
                    ],
                )
            ]
        )


def test_negative_row_count_rejected():
    with pytest.raises(ValidationError):
        TableProfile(
            name="customers",
            row_count=-1,
            columns=[
                ColumnProfile(
                    name="customer_id",
                    data_type="INTEGER",
                    nullable=False,
                    null_count=0,
                )
            ],
        )


def test_negative_null_count_rejected():
    with pytest.raises(ValidationError):
        ColumnProfile(
            name="customer_id",
            data_type="INTEGER",
            nullable=False,
            null_count=-1,
        )


def test_empty_tables_rejected():
    with pytest.raises(ValidationError):
        SourceProfile(
            source_type="csv",
            tables=[],
        )


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        SourceProfile(
            source_type="csv",
            tables=[
                TableProfile(
                    name="customers",
                    row_count=100,
                    columns=[
                        ColumnProfile(
                            name="customer_id",
                            data_type="INTEGER",
                            nullable=False,
                            null_count=0,
                        )
                    ],
                )
            ],
            hallucinated_field="bad",
        )


def test_empty_column_name_rejected():
    with pytest.raises(ValidationError):
        ColumnProfile(
            name="",
            data_type="INTEGER",
            nullable=False,
            null_count=0,
        )


def test_nested_multiple_tables():
    profile = SourceProfile(
        source_type="csv",
        tables=[
            TableProfile(
                name="customers",
                row_count=100,
                columns=[
                    ColumnProfile(
                        name="customer_id",
                        data_type="INTEGER",
                        nullable=False,
                        null_count=0,
                    )
                ],
            ),
            TableProfile(
                name="orders",
                row_count=250,
                columns=[
                    ColumnProfile(
                        name="order_id",
                        data_type="INTEGER",
                        nullable=False,
                        null_count=0,
                    )
                ],
            ),
        ],
    )

    assert len(profile.tables) == 2
