import pytest
from CDRPS.src.ingestion.file_loader import (
    load_file,
    load_upload_bytes,
    validate_upload_bytes,
)

def test_load_file_scenarios(tmp_path):
    csv = tmp_path / "test.csv"
    csv.write_text("a,b\n1,2\n3,4\n")
    assert len(load_file(str(csv))) == 2
    
    with pytest.raises(ValueError):
        bad = tmp_path / "bad.txt"
        bad.write_text("hi")
        load_file(str(bad))


def test_upload_byte_and_empty_validation():
    validate_upload_bytes(b"a,b\n1,2\n", "test.csv")
    with pytest.raises(ValueError, match="empty"):
        validate_upload_bytes(b"", "test.csv")
    with pytest.raises(ValueError, match="unsupported|Unsupported"):
        validate_upload_bytes(b"a,b", "test.txt")


def test_malformed_csv_and_text_only_bytes_are_actionable():
    with pytest.raises(ValueError, match="could not be parsed|file|CSV"):
        load_upload_bytes(b"\x00\x01\x02", "bad.csv")
    with pytest.raises(ValueError, match="no data rows"):
        load_upload_bytes(b"a,b\n", "empty.csv")