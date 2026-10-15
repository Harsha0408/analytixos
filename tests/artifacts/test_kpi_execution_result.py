import pytest
from pydantic import ValidationError

from app.artifacts.kpi_execution_result import (
    KPIExecutionResult,
    KPIExecutionStatus,
)


def test_successful_kpi_execution_result():

    result = KPIExecutionResult(
        kpi_name="revenue",
        status=KPIExecutionStatus.SUCCESS,
        value=125000,
        sql="SELECT SUM(revenue) FROM orders",
        query_id="01abc",
    )

    assert result.kpi_name == "revenue"
    assert result.status == KPIExecutionStatus.SUCCESS
    assert result.value == 125000
    assert result.query_id == "01abc"
    assert result.error_message is None


def test_failed_kpi_execution_result():

    result = KPIExecutionResult(
        kpi_name="revenue",
        status=KPIExecutionStatus.FAILED,
        value=None,
        sql="SELECT SUM(revenue) FROM orders",
        error_message="Snowflake execution failed",
    )

    assert result.status == KPIExecutionStatus.FAILED
    assert result.value is None
    assert result.error_message == (
        "Snowflake execution failed"
    )


def test_extra_fields_rejected():

    with pytest.raises(ValidationError):

        KPIExecutionResult(
            kpi_name="revenue",
            status=KPIExecutionStatus.SUCCESS,
            value=100,
            sql="SELECT 100",
            unexpected_field="bad",
        )