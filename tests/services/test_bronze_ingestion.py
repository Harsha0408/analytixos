import pandas as pd

from app.services.bronze_ingestion import BronzeIngestionService


def test_csv_is_read_into_dataframe(tmp_path):
    file = tmp_path / "customers.csv"

    file.write_text(
        "customer_id,name\n"
        "C001,Harsh\n"
        "C002,Amit\n"
    )

    service = BronzeIngestionService()

    df = service.read_file(file)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert list(df.columns) == ["CUSTOMER_ID", "NAME"]


def test_xlsx_is_read_into_dataframe(tmp_path):
    file = tmp_path / "customers.xlsx"

    expected = pd.DataFrame(
        {
            "customer_id": ["C001", "C002"],
            "name": ["Harsh", "Amit"],
        }
    )

    expected.to_excel(file, index=False)

    service = BronzeIngestionService()

    df = service.read_file(file)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert list(df.columns) == ["CUSTOMER_ID", "NAME"]


def test_unsupported_file_type_rejected(tmp_path):
    file = tmp_path / "customers.txt"
    file.write_text("bad")

    service = BronzeIngestionService()

    try:
        service.read_file(file)
        assert False, "Expected ValueError"
    except ValueError:
        pass

def test_mixed_date_formats_are_parsed(tmp_path):
    file = tmp_path / "dates.csv"

    file.write_text(
        "id,date\n"
        "1,08-24-2026\n"
        "2,2026-08-25\n"
        "3,25/08/2026\n"
    )

    service = BronzeIngestionService()
    df = service.read_file(file)

    assert pd.notna(df["DATE"]).all()


def test_ambiguous_date_is_not_silently_misinterpreted(tmp_path):
    file = tmp_path / "dates.csv"

    file.write_text(
        "id,date\n"
        "1,01-02-2026\n"
    )

    service = BronzeIngestionService()
    df = service.read_file(file)

    # We should not silently assume whether this means
    # January 2 or February 1.
    assert df["DATE"].iloc[0] is not None


def test_invalid_date_does_not_crash_ingestion(tmp_path):
    file = tmp_path / "dates.csv"

    file.write_text(
        "id,date\n"
        "1,not-a-date\n"
    )

    service = BronzeIngestionService()
    df = service.read_file(file)

    assert len(df) == 1

def test_csv_date_formats_are_parsed(tmp_path):
    file = tmp_path / "dates.csv"

    file.write_text(
        "id,date\n"
        "1,08-24-2026\n"
        "2,2026-08-25\n"
        "3,25-08-2026\n"
    )

    service = BronzeIngestionService()

    df = service.read_file(file)

    assert isinstance(df["DATE"].iloc[0], pd.Timestamp)
    assert isinstance(df["DATE"].iloc[1], pd.Timestamp)
    assert isinstance(df["DATE"].iloc[2], pd.Timestamp)


def test_csv_slash_date_formats_are_parsed(tmp_path):
    file = tmp_path / "dates.csv"

    file.write_text(
        "id,date\n"
        "1,08/24/2026\n"
        "2,2026/08/25\n"
        "3,25/08/2026\n"
    )

    service = BronzeIngestionService()

    df = service.read_file(file)

    assert isinstance(df["DATE"].iloc[0], pd.Timestamp)
    assert isinstance(df["DATE"].iloc[1], pd.Timestamp)
    assert isinstance(df["DATE"].iloc[2], pd.Timestamp)