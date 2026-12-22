import logfire
from pptx import Presentation


def parse_pptx(file_path: str) -> str:
    """Extract text from PowerPoint slide shapes and tables."""
    with logfire.span("PPTX Parsing", filename=file_path):
        presentation = Presentation(file_path)
        parts = []
        for slide in presentation.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    parts.append(shape.text)
                elif shape.has_table:
                    parts.extend(
                        cell.text
                        for row in shape.table.rows
                        for cell in row.cells
                    )
        return "\n".join(part for part in parts if part.strip())
