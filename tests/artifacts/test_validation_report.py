import pytest
from pydantic import ValidationError

from app.artifacts.validation_report import (
    ValidationCheck,
    ValidationReport,
    ValidationSeverity,
    ValidationStatus,
)


def valid_check():
    return ValidationCheck(
        check_name="silver_schema_validation",
        status=ValidationStatus.PASSED,
        message="Silver schema validation passed.",
        severity=ValidationSeverity.INFO,
    )


def valid_report():
    return ValidationReport(
        overall_status=ValidationStatus.PASSED,
        checks=[valid_check()],
        failed_checks=0,
    )


def test_valid_validation_report():
    report = valid_report()

    assert report.overall_status == ValidationStatus.PASSED
    assert len(report.checks) == 1
    assert report.failed_checks == 0


def test_empty_checks_rejected():
    with pytest.raises(ValidationError):
        ValidationReport(
            overall_status=ValidationStatus.PASSED,
            checks=[],
            failed_checks=0,
        )


def test_empty_check_name_rejected():
    with pytest.raises(ValidationError):
        ValidationCheck(
            check_name="",
            status=ValidationStatus.PASSED,
            message="Validation passed.",
            severity=ValidationSeverity.INFO,
        )


def test_empty_message_rejected():
    with pytest.raises(ValidationError):
        ValidationCheck(
            check_name="schema_check",
            status=ValidationStatus.PASSED,
            message="",
            severity=ValidationSeverity.INFO,
        )


def test_invalid_status_rejected():
    with pytest.raises(ValidationError):
        ValidationCheck(
            check_name="schema_check",
            status="invalid",
            message="Validation result.",
            severity=ValidationSeverity.INFO,
        )


def test_invalid_severity_rejected():
    with pytest.raises(ValidationError):
        ValidationCheck(
            check_name="schema_check",
            status=ValidationStatus.FAILED,
            message="Validation failed.",
            severity="critical",
        )


def test_negative_failed_checks_rejected():
    with pytest.raises(ValidationError):
        ValidationReport(
            overall_status=ValidationStatus.FAILED,
            checks=[
                ValidationCheck(
                    check_name="schema_check",
                    status=ValidationStatus.FAILED,
                    message="Validation failed.",
                    severity=ValidationSeverity.ERROR,
                )
            ],
            failed_checks=-1,
        )


def test_failed_validation_supported():
    report = ValidationReport(
        overall_status=ValidationStatus.FAILED,
        checks=[
            ValidationCheck(
                check_name="gold_sql_validation",
                status=ValidationStatus.FAILED,
                message="Generated SQL failed validation.",
                severity=ValidationSeverity.ERROR,
            )
        ],
        failed_checks=1,
    )

    assert report.overall_status == ValidationStatus.FAILED
    assert report.failed_checks == 1


def test_warning_check_supported():
    check = ValidationCheck(
        check_name="null_check",
        status=ValidationStatus.PASSED,
        message="Nullable fields detected.",
        severity=ValidationSeverity.WARNING,
    )

    assert check.severity == ValidationSeverity.WARNING


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        ValidationCheck(
            check_name="schema_check",
            status=ValidationStatus.PASSED,
            message="Validation passed.",
            severity=ValidationSeverity.INFO,
            hallucinated_field="bad",
        )


def test_multiple_checks_supported():
    report = ValidationReport(
        overall_status=ValidationStatus.FAILED,
        checks=[
            valid_check(),
            ValidationCheck(
                check_name="gold_sql_validation",
                status=ValidationStatus.FAILED,
                message="SQL validation failed.",
                severity=ValidationSeverity.ERROR,
            ),
        ],
        failed_checks=1,
    )

    assert len(report.checks) == 2
    assert report.failed_checks == 1
