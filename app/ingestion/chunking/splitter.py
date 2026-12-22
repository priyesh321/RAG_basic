from typing import List
import logfire


def chunk_text(text:str, chunk_size:int=1500) -> List[str]:
    """
    Splits text into chunks of a specified size.
    """
    with logfire.span("📄 Chunking Text", text_length=len(text), chunk_size=chunk_size):

        if not text.strip():
            logfire.warning("⚠️ Received empty text for chunking.")
            return []

        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""

        for p in paragraphs:
            if len(current_chunk) + len(p)  < chunk_size:
                current_chunk += p + "\n\n"
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = p + "\n\n"

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        logfire.info(f"✅ Chunked text into {len(chunks)} chunks.")

        valid_chunks = [chunk for chunk in chunks if chunk.strip()]
        logfire.info(f"✅ Filtered out empty chunks. {len(valid_chunks)} valid chunks remain.")
        return valid_chunks