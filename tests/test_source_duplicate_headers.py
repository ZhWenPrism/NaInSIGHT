import gzip
import pytest
from nainsight.data.readers import read_source


@pytest.mark.parametrize("compressed", [False, True])
def test_duplicate_source_headers_cannot_select_an_arbitrary_measurement(tmp_path, compressed):
    path = tmp_path / ("source.csv.gz" if compressed else "source.csv")
    text = "\ufeffidentifier,value,value\n001,2,3\n"
    if compressed:
        with gzip.open(path, "wt", encoding="utf-8") as handle: handle.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate CSV"):
        read_source({"path": str(path), "columns": {"id": "identifier", "value": "value"}})


def test_literal_identifiers_and_shared_column_mappings_remain_supported(tmp_path):
    path = tmp_path / "valid.csv"
    path.write_text("identifier,value\n001,2\n", encoding="utf-8")
    frame = read_source({"path": str(path), "columns": {"id": "identifier", "copy": "identifier", "value": "value"}})
    assert frame.to_dict("list") == {"id": ["001"], "copy": ["001"], "value": ["2"]}
