"""PDF の取り込み。使えないファイルは黙って飛ばさず、理由をつけて報告する。"""

import re
import tomllib
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

MIN_CHARS_PER_PAGE = 20


@dataclass(frozen=True)
class Document:
    file: str
    title: str
    date: str
    publisher: str
    url: str
    pages: list[str]  # pages[0] が 1 ページ目


@dataclass(frozen=True)
class Skipped:
    file: str
    reason: str


def normalize(text: str) -> str:
    """全角英数字をそろえ、行の中の余分な空白をつめる。改行は表の行の区切りなので残す。"""
    text = unicodedata.normalize("NFKC", text).replace("\r", "")
    # PDF の文字送りで入る空白（「建 設 委 員 会」）をつなぐ。前後とも 1 文字だけのときに限る
    text = re.sub(r"(?<![^\s])([^\x00-\x7f]) (?=[^\x00-\x7f](?:\s|$))", r"\1", text)
    lines = (re.sub(r"[ \t\u3000]+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def read_pdf(path: Path) -> list[str] | Skipped:
    head = path.read_bytes()[:1024]
    if b"%PDF-" not in head:
        kind = "HTML（リンク切れのエラーページなど）" if b"<html" in head.lower() else "PDF ではない"
        return Skipped(path.name, f"中身が{kind}")
    try:
        pdf = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as e:
        return Skipped(path.name, f"PDF を開けない：{e}")
    try:
        pages = [normalize(pdf[i].get_textpage().get_text_range()) for i in range(len(pdf))]
    finally:
        pdf.close()
    if not any(len(p) >= MIN_CHARS_PER_PAGE for p in pages):
        return Skipped(path.name, "文字情報がない（スキャン画像。OCR が必要）")
    return pages


def load_corpus(corpus_dir: Path, manifest: Path) -> tuple[list[Document], list[Skipped]]:
    entries = tomllib.loads(manifest.read_text("utf-8"))["document"]
    by_file = {e["file"]: e for e in entries}
    docs: list[Document] = []
    skipped: list[Skipped] = []
    for path in sorted(corpus_dir.glob("*.pdf")):
        result = read_pdf(path)
        if isinstance(result, Skipped):
            skipped.append(result)
        elif (e := by_file.get(path.name)) is None:
            skipped.append(Skipped(path.name, f"{manifest.name} に題名・日付の記載がない"))
        else:
            docs.append(Document(path.name, e["title"], e["date"], e["publisher"], e.get("url", ""), result))
    present = {p.name for p in corpus_dir.glob("*.pdf")}
    skipped += [Skipped(f, "ファイルがない") for f in by_file if f not in present]
    return docs, skipped
