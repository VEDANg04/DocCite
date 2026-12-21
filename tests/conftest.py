from pathlib import Path

import pytest
from pypdf import PdfWriter


def _write_pdf(path: Path, text: bytes) -> Path:
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    from pypdf.generic import (
        DecodedStreamObject,
        DictionaryObject,
        NameObject,
    )

    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 200 Td (" + text + b") Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
    })
    with path.open("wb") as output:
        writer.write(output)
    return path


@pytest.fixture
def fixture_pdf(tmp_path: Path) -> Path:
    """Build a tiny one-page PDF fixture for extraction and retrieval tests."""
    return _write_pdf(tmp_path / "notes.pdf", b"The project meeting is on Tuesday.")


@pytest.fixture
def other_pdf(tmp_path: Path) -> Path:
    """A different one-page PDF, for testing re-uploads of a changed file."""
    return _write_pdf(tmp_path / "notes-v2.pdf", b"The project meeting moved to Thursday.")
