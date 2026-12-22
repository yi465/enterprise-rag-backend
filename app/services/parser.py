"""把上传的文件转成纯文本：支持 .md / .markdown / .txt / .pdf / .docx"""
import io


def parse_file(filename: str, data: bytes) -> str:
    name = (filename or "").lower()

    if name.endswith((".md", ".markdown", ".txt")):
        return data.decode("utf-8", errors="ignore")

    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if name.endswith(".docx"):
        from docx import Document as DocxDocument

        doc = DocxDocument(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        # Word 里的表格也提取出来，用 | 分隔单元格
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(parts)

    raise ValueError(f"不支持的文件类型: {filename}")
