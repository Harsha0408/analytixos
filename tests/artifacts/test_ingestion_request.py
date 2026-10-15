import pytest
from pydantic import ValidationError

from app.artifacts.ingestion_request import (
    FileType,
    IngestionMode,
    IngestionRequest,
    IngestionTarget,
    SourceFile,
)


def valid_request():
    return IngestionRequest(
        dataset_id="dataset_customers",
        file=SourceFile(
            filename="customers.csv",
            file_type=FileType.CSV,
            size_bytes=1024,
        ),
        target=IngestionTarget(
            table_name="customers",
            business_key=["customer_id"],
        ),
        ingestion_mode=IngestionMode.INITIAL_BATCH,
    )


def test_valid_initial_batch_request():
    request = valid_request()

    assert request.dataset_id == "dataset_customers"
    assert request.file.file_type == FileType.CSV
    assert (
        request.ingestion_mode
        == IngestionMode.INITIAL_BATCH
    )


def test_valid_incremental_batch_request():
    request = valid_request()

    request.ingestion_mode = (
        IngestionMode.INCREMENTAL_BATCH
    )

    assert (
        request.ingestion_mode
        == IngestionMode.INCREMENTAL_BATCH
    )


def test_xlsx_supported():
    request = valid_request()

    request.file.file_type = FileType.XLSX

    assert request.file.file_type == FileType.XLSX


def test_empty_filename_rejected():
    with pytest.raises(ValidationError):
        SourceFile(
            filename="",
            file_type=FileType.CSV,
            size_bytes=100,
        )


def test_zero_file_size_rejected():
    with pytest.raises(ValidationError):
        SourceFile(
            filename="customers.csv",
            file_type=FileType.CSV,
            size_bytes=0,
        )


def test_negative_file_size_rejected():
    with pytest.raises(ValidationError):
        SourceFile(
            filename="customers.csv",
            file_type=FileType.CSV,
            size_bytes=-1,
        )


def test_invalid_file_type_rejected():
    with pytest.raises(ValidationError):
        SourceFile(
            filename="customers.json",
            file_type="json",
            size_bytes=100,
        )


def test_empty_table_name_rejected():
    with pytest.raises(ValidationError):
        IngestionTarget(
            table_name="",
            business_key=["customer_id"],
        )


def test_empty_business_key_is_allowed_for_initial_ingestion_target():
    target = IngestionTarget(table_name="monthly_prices", business_key=[])
    assert target.business_key == []


def test_business_key_defaults_to_empty_for_initial_ingestion_target():
    target = IngestionTarget(table_name="monthly_prices")
    assert target.business_key == []


def test_composite_business_key_supported():
    target = IngestionTarget(
        table_name="order_items",
        business_key=[
            "order_id",
            "product_id",
        ],
    )

    assert len(target.business_key) == 2


def test_invalid_ingestion_mode_rejected():
    with pytest.raises(ValidationError):
        IngestionRequest(
            dataset_id="dataset_customers",
            file={
                "filename": "customers.csv",
                "file_type": "csv",
                "size_bytes": 100,
            },
            target={
                "table_name": "customers",
                "business_key": ["customer_id"],
            },
            ingestion_mode="realtime",
        )


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        SourceFile(
            filename="customers.csv",
            file_type=FileType.CSV,
            size_bytes=100,
            hallucinated_field="bad",
        )


def test_missing_dataset_id_rejected():
    with pytest.raises(ValidationError):
        IngestionRequest(
            file={
                "filename": "customers.csv",
                "file_type": "csv",
                "size_bytes": 100,
            },
            target={
                "table_name": "customers",
                "business_key": ["customer_id"],
            },
            ingestion_mode=IngestionMode.INITIAL_BATCH,
        )


def test_missing_file_rejected():
    with pytest.raises(ValidationError):
        IngestionRequest(
            dataset_id="dataset_customers",
            target={
                "table_name": "customers",
                "business_key": ["customer_id"],
            },
            ingestion_mode=IngestionMode.INITIAL_BATCH,
        )


def test_missing_business_key_allowed_for_initial_batch():
    request = IngestionRequest(
        dataset_id="dataset_monthly_prices",
        file={"filename": "monthly_prices.csv", "file_type": "csv", "size_bytes": 100},
        target={"table_name": "monthly_prices"},
        ingestion_mode=IngestionMode.INITIAL_BATCH,
    )
    assert request.target.business_key == []


def test_missing_business_key_rejected_for_incremental_batch():
    with pytest.raises(ValidationError, match="Incremental ingestion requires a reliable business key"):
        IngestionRequest(
            dataset_id="dataset_monthly_prices",
            file={"filename": "monthly_prices.csv", "file_type": "csv", "size_bytes": 100},
            target={"table_name": "monthly_prices"},
            ingestion_mode=IngestionMode.INCREMENTAL_BATCH,
        )
