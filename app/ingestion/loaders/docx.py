import logfire
from docx import Document


def parse_docx(file_path: str) -> str:
    """Extract paragraph and table text from a Word document."""
    with logfire.span("DOCX Parsing", filename=file_path):
        document = Document(file_path)
        parts = [paragraph.text for paragraph in document.paragraphs]
        parts.extend(
            cell.text
            for table in document.tables
            for row in table.rows
            for cell in row.cells
        )
        return "\n".join(part for part in parts if part.strip())
