import json
import pytest

from app import core


def test_load_valid_documents(tmp_path, monkeypatch):

    # Arrange
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    documents = [
        {
            "id": "hr-leave",
            "text": "Annual leave is 21 working days."
        }
    ]

    path = data_dir / "documents.json"

    path.write_text(
        json.dumps(documents),
        encoding="utf-8"
    )

    monkeypatch.setattr(core, "ROOT", tmp_path)

    # Act
    actual = core.load_docs()

    # Assert
    assert actual == documents
    assert len(actual) == 1






def test_duplicate_document_ids(tmp_path, monkeypatch):

    data_dir = tmp_path / "data"
    data_dir.mkdir()

    documents = [
        {"id": "hr-leave", "text": "First policy"},
        {"id": "hr-leave", "text": "Second policy"}
    ]

    (data_dir / "documents.json").write_text(
        json.dumps(documents),
        encoding="utf-8"
    )

    monkeypatch.setattr(core, "ROOT", tmp_path)

    with pytest.raises(
        ValueError,
        match="Duplicate document IDs"
    ):
        core.load_docs()




def test_missing_document_file(tmp_path, monkeypatch):

    monkeypatch.setattr(core, "ROOT", tmp_path)

    with pytest.raises(FileNotFoundError):
        core.load_docs()