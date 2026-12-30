"""ページをまたがないチャンク分割。

ページをまたがないので、引用のページ番号が必ず正しい。区切りは行（予算書では 1 行 = 1 事業）。
"""

from dataclasses import asdict, dataclass

from .corpus import MIN_CHARS_PER_PAGE, Document

TARGET_CHARS = 450
OVERLAP_LINES = 2


@dataclass(frozen=True)
class Chunk:
    id: int
    file: str
    title: str
    date: str
    url: str
    page: int
    text: str

    @property
    def source(self) -> str:
        return f"{self.url or self.file}#page={self.page}"

    @property
    def index_text(self) -> str:
        """検索用の文。年度違いの同じ表を区別できるよう、文書名と日付を前につける。"""
        return f"{self.title}（{self.date}）\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def split_page(text: str, target: int = TARGET_CHARS, overlap: int = OVERLAP_LINES) -> list[str]:
    lines = text.split("\n")
    out: list[str] = []
    start = 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and (end == start or size + len(lines[end]) <= target):
            size += len(lines[end])
            end += 1
        out.append("\n".join(lines[start:end]))
        if end >= len(lines):
            break
        start = max(end - overlap, start + 1)
    return out


def chunk_documents(docs: list[Document]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for d in docs:
        for page_no, page in enumerate(d.pages, 1):
            if len(page) < MIN_CHARS_PER_PAGE:
                continue
            for text in split_page(page):
                chunks.append(Chunk(len(chunks), d.file, d.title, d.date, d.url, page_no, text))
    return chunks
