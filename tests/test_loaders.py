import pytest

from paperpilot.loaders import _clean, load_path


def test_clean_joins_broken_words_but_keeps_real_hyphens():
    assert _clean("fore-\ncasting") == "forecasting"
    assert _clean("VMD-\nTCN") == "VMD- TCN"  # capital letter after the hyphen: not a broken word
    assert _clean("a   b\n\nc") == "a b c"


def test_load_folder_reads_txt_and_md_and_skips_readme(tmp_path):
    (tmp_path / "paper.txt").write_text("Conformal prediction gives intervals.")
    (tmp_path / "notes.md").write_text("# Notes\nTCN captures temporal patterns.")
    (tmp_path / "README.md").write_text("ignore me")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    docs = load_path(tmp_path)
    assert sorted(d.metadata["source"] for d in docs) == ["notes.md", "paper.txt"]
    assert all("page" not in d.metadata for d in docs)


def test_load_pdf_keeps_page_numbers(tmp_path):
    reportlab = pytest.importorskip("reportlab.pdfgen.canvas")
    pdf = tmp_path / "paper.pdf"
    c = reportlab.Canvas(str(pdf))
    for text in ("First page about forecasting.", "Second page about uncertainty."):
        c.drawString(72, 720, text)
        c.showPage()
    c.save()
    docs = load_path(pdf)
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "uncertainty" in docs[1].page_content


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_path(tmp_path / "nope.pdf")
