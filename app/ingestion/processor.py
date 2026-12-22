import os
import sys
import uuid
import json
import logfire


from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import Settings
from app.services.retrieval.embeddings import (
    EmbeddingFallbackTriggered,
    embed_texts,
    get_embeddings_dim,
)
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.docx import parse_docx
from app.ingestion.loaders.pptx import parse_pptx
from app.ingestion.chunking.splitter import chunk_text

logfire.configure(
    service_name="enterprise-ingestion-service",
   
)

PROCESSED_DATA_DIR = "processed_data"

# Initialize Qdrant client
qdrant_client = QdrantClient(
    url=Settings.QDRANT_CLUSTER_ENDPOINT,
    api_key=Settings.QDRANT_API_KEY,
)

def save_processed_locally(data: dict, filename: str, source_type: str):
    """Saves processed data to a local JSON file."""
    source_dir = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(source_dir, exist_ok=True)
    file_path = os.path.join(source_dir, filename)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    logfire.info(f"Processed data saved locally at: {file_path}")
    return file_path

def process_file(file_path: str, source_type: str, filename: str):
    """parse -> chunk -> save_locally -> embed -> index in Qdrant"""
    # The source type is a category (for example, "true" or "noisy");
    # select the parser independently using the document's extension.
    extension = os.path.splitext(file_path)[1].lower()
    parsers = {
        ".pdf": parse_pdf,
        ".txt": parse_text,
        ".html": parse_html,
        ".htm": parse_html,
        ".docx": parse_docx,
        ".pptx": parse_pptx,
    }
    parser = parsers.get(extension)
    if parser is None:
        logfire.error(f"Unsupported file extension: {extension or '(none)'}")
        raise ValueError(f"Unsupported file extension: {extension or '(none)'}")
    text = parser(file_path)

    # Step 2: Chunk the text
    chunks = chunk_text(text)
    if not chunks:
        logfire.warning(f"No chunks generated for {filename}. Skipping further processing.")
        return
    logfire.info(f"File {filename} parsed and chunked into {len(chunks)} chunks.")

    # Step 3: Save processed data locally
    processed_data = {
        "filename": filename,
        "source_type": source_type,
        "chunks": chunks
    }
    logfire.info(f"Saving processed data for {filename} locally.")
    save_processed_locally(processed_data, filename + ".json", source_type)

    # Step 4: Embed the chunks
    embeddings = embed_texts(chunks)
    logfire.info(f"Embedded {len(embeddings)} chunks from {filename}.")

    # Step 5: Index in Qdrant
    collection_name = f"{source_type}_collection"
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=get_embeddings_dim(),
                distance=models.Distance.COSINE,
            ),
        )
    
    points = [
        models.PointStruct(id=str(uuid.uuid4()), vector=embedding, payload={"text": chunk, "source": filename, "source_type": source_type})
        for embedding, chunk in zip(embeddings, chunks)
    ]
    
    qdrant_client.upsert(
        collection_name=collection_name,
        points=points
    )
    
    logfire.info(f"Indexed {len(points)} chunks from {filename} into Qdrant collection '{collection_name}'.")




def process_directory(directory_path: str, source_type: str):
    """Processes all files in a directory."""
    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if os.path.isfile(file_path):
            logfire.info(f"Processing file: {file_path}")
            process_file(file_path, source_type, filename)


def _classify_source_type(name: str, fallback: str) -> str:
    lowered_name = name.lower()
    if "true" in lowered_name:
        return "true"
    if "noisy" in lowered_name:
        return "noisy"
    return fallback


def _target_collection_names(source_types: set[str]) -> set[str]:
    collection_names = {Settings.QDRANT_COLLECTION_NAME}
    collection_names.update(f"{source_type}_collection" for source_type in source_types)
    return collection_names


def _delete_target_collections(source_types: set[str]) -> None:
    for collection_name in sorted(_target_collection_names(source_types)):
        if qdrant_client.collection_exists(collection_name):
            qdrant_client.delete_collection(collection_name)
            logfire.info(f"Collection '{collection_name}' deleted.")


def _ensure_collection(collection_name: str, dimension: int) -> None:
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE,
            ),
        )
        logfire.info(f"Created collection '{collection_name}' ({dimension}-dim, Cosine).")


def _collection_dimension(collection_name: str) -> int:
    collection = qdrant_client.get_collection(collection_name)
    vectors = collection.config.params.vectors
    if not isinstance(vectors, models.VectorParams):
        raise ValueError(f"Collection '{collection_name}' uses named vectors, which this ingester does not support.")
    return vectors.size


def _reset_mismatched_collections(source_types: set[str], dimension: int) -> None:
    mismatched = []
    for collection_name in sorted(_target_collection_names(source_types)):
        if not qdrant_client.collection_exists(collection_name):
            continue
        current_dimension = _collection_dimension(collection_name)
        if current_dimension != dimension:
            mismatched.append((collection_name, current_dimension))

    if mismatched:
        logfire.warning(
            f"Existing collection dimensions do not match the active {dimension}-dim embedding model: "
            f"{mismatched}. Rebuilding the target collections."
        )
        _delete_target_collections(source_types)


def _process_target(base_dir: str, subdirs: list[str], source_types: set[str]) -> None:
    if not subdirs:
        source_type = next(iter(source_types))
        logfire.info(f"No sub-folders found — processing '{base_dir}' as '{source_type}'.")
        process_directory(base_dir, source_type)
        return

    for subdir in subdirs:
        source_type = _classify_source_type(subdir, subdir)
        process_directory(os.path.join(base_dir, subdir), source_type)


def run_universal_ingestion(base_dir: str, explicit_source_type: str = None, wipe: bool = False):
    """
    Scan base_dir, map sub-folders to source types, and ingest all documents.
    Pass --wipe to drop and recreate the ingestion collections for this target.
    """
    with logfire.span("Universal Ingestion Started", base_directory=base_dir):
        subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        if subdirs:
            source_types = {_classify_source_type(subdir, subdir) for subdir in subdirs}
        else:
            base_name = os.path.basename(os.path.normpath(base_dir))
            source_type = explicit_source_type or _classify_source_type(base_name, "general")
            source_types = {source_type}

        # Wipe collection if requested
        if wipe:
            with logfire.span("Wiping Collection"):
                _delete_target_collections(source_types)

        dimension = get_embeddings_dim()
        _reset_mismatched_collections(source_types, dimension)
        _ensure_collection(Settings.QDRANT_COLLECTION_NAME, dimension)
        try:
            _process_target(base_dir, subdirs, source_types)
        except EmbeddingFallbackTriggered:
            logfire.warning(
                "Switching to local embeddings; clearing target collections and "
                "reprocessing all files with the local model."
            )
            _delete_target_collections(source_types)
            _ensure_collection(Settings.QDRANT_COLLECTION_NAME, get_embeddings_dim())
            _process_target(base_dir, subdirs, source_types)


if __name__ == "__main__":
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logfire.info("Ingestion job completed.")