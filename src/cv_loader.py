"""Shared path and upload readers for CV text."""

import io
import re
from pathlib import Path


def extract_text_from_file(file_path_or_bytes, filename: str | None = None) -> str:
    """Read a filesystem path or uploaded bytes as PDF, DOCX, HTML or plain text."""
    if not file_path_or_bytes:
        return ""

    if isinstance(file_path_or_bytes, (str, Path)):
        path = Path(file_path_or_bytes)
        filename = filename or path.name
        data = path.read_bytes()
    elif isinstance(file_path_or_bytes, (bytes, bytearray)):
        data = bytes(file_path_or_bytes)
    else:
        return ""

    extension = Path(filename or "").suffix.lower()
    if extension == ".pdf":
        try:
            import pymupdf

            pages = []
            with pymupdf.open(stream=data, filetype="pdf") as document:
                for page in document:
                    blocks = page.get_text("blocks", sort=True)
                    text = "\n\n".join(block[4].strip() for block in blocks if block[6] == 0 and block[4].strip())
                    if text:
                        pages.append(text)
            if pages:
                return "\n\n".join(pages)
        except Exception as exc:
            print(f"PyMuPDF could not read {filename}: {exc}. Trying pypdf.")

        try:
            import pypdf

            reader = pypdf.PdfReader(io.BytesIO(data))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            return "\n\n".join(text for text in pages if text)
        except Exception as exc:
            print(f"Could not read PDF {filename}: {exc}")
            return ""

    if extension == ".docx":
        try:
            import docx

            document = docx.Document(io.BytesIO(data))
            paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
            for table in document.tables:
                for row in table.rows:
                    cells = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if cells:
                        paragraphs.append(cells)
            return "\n".join(paragraphs)
        except Exception as exc:
            print(f"Could not read DOCX {filename}: {exc}")
            return ""

    text = data.decode("utf-8", errors="ignore")
    if extension in (".html", ".htm"):
        text = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", text).strip()
    return text
