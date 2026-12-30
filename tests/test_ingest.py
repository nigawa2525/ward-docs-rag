import pypdfium2 as pdfium

from ward_docs_rag.chunk import chunk_documents, split_page
from ward_docs_rag.corpus import Document, Skipped, load_corpus, normalize, read_pdf


def test_normalize_joins_spaced_letters_but_keeps_table_columns():
    assert normalize("建 設 委 員 会 資 料\r\n") == "建設委員会資料"
    assert normalize("水族館運営費　２３９，６６１ 千円") == "水族館運営費 239,661 千円"


def test_html_error_page_saved_as_pdf_is_reported(tmp_path):
    p = tmp_path / "x.pdf"
    p.write_text("<!DOCTYPE html><html><title>見つかりませんでした</title>")
    result = read_pdf(p)
    assert isinstance(result, Skipped) and "HTML" in result.reason


def test_scanned_pdf_is_reported(tmp_path):
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)
    pdf.save(tmp_path / "scan.pdf")
    result = read_pdf(tmp_path / "scan.pdf")
    assert isinstance(result, Skipped) and "OCR" in result.reason


def test_missing_and_unlisted_files_are_reported(tmp_path):
    (tmp_path / "unlisted.pdf").write_text("<html>")
    manifest = tmp_path / "corpus.toml"
    manifest.write_text('[[document]]\nfile="gone.pdf"\ntitle="t"\ndate="2026"\npublisher="p"\n')
    docs, skipped = load_corpus(tmp_path, manifest)
    assert docs == [] and {s.file for s in skipped} == {"unlisted.pdf", "gone.pdf"}


def test_split_page_keeps_every_line_and_ends():
    lines = [f"{i} 事業 {'あ' * 40}" for i in range(50)] + ["長い行" * 400]
    parts = split_page("\n".join(lines), target=200, overlap=2)
    seen = [line for p in parts for line in p.split("\n")]
    assert set(seen) == set(lines) and parts[-1].endswith(lines[-1])


def test_chunks_never_cross_pages():
    doc = Document("a.pdf", "題", "2026", "区", "", ["一" * 30, "", "三" * 30])
    assert [(c.page, c.text) for c in chunk_documents([doc])] == [(1, "一" * 30), (3, "三" * 30)]
