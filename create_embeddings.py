import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document


DEFAULT_INDEX_NAME = "reschatbot"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_report_data(json_path: str | Path = "final_output.json") -> dict:
    """Load extracted medical report JSON."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Report JSON not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_documents(data: dict) -> list[Document]:
    """Convert extracted report dictionary into LangChain Document objects."""
    documents: list[Document] = []

    patient_info = data.get("patient_info", {})
    patient_text = (
        "Patient Information:\n"
        f"Name: {patient_info.get('name', 'N/A')}\n"
        f"Age: {patient_info.get('age', 'N/A')}\n"
        f"Gender: {patient_info.get('gender', 'N/A')}\n"
        f"Lab Number: {patient_info.get('lab_no', 'N/A')}\n"
        f"Collected: {patient_info.get('collected', 'N/A')}\n"
        f"Report Status: {patient_info.get('report_status', 'N/A')}\n"
    )
    documents.append(
        Document(page_content=patient_text, metadata={"type": "patient_info"})
    )

    for test in data.get("tests", []):
        reference_range = (
            test.get("bio_ref_interval")
            or test.get("reference_range")
            or "N/A"
        )
        test_text = (
            f"Test: {test.get('test_name', 'N/A')}\n"
            f"Result: {test.get('result', 'N/A')}\n"
            f"Units: {test.get('units', 'N/A')}\n"
            f"Reference Range: {reference_range}\n"
        )
        documents.append(
            Document(
                page_content=test_text,
                metadata={
                    "type": "test_result",
                    "test_name": test.get("test_name", "Unknown"),
                },
            )
        )

    return documents


def upload_embeddings(
    json_path: str | Path = "final_output.json",
    index_name: str | None = None,
    embedding_model: str | None = None,
) -> int:
    """Create embeddings for the report JSON and upload them to Pinecone."""
    load_dotenv()

    pinecone_api_key = (os.getenv("PINECONE_API_KEY") or "").strip()
    if not pinecone_api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is not configured. Set it in your environment or .env file."
        )

    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_pinecone import PineconeVectorStore
    from pinecone import Pinecone

    Pinecone(api_key=pinecone_api_key)

    data = load_report_data(json_path)
    documents = build_documents(data)

    resolved_model = embedding_model or os.getenv(
        "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
    )
    resolved_index = index_name or os.getenv("PINECONE_INDEX", DEFAULT_INDEX_NAME)

    embeddings = HuggingFaceEmbeddings(model_name=resolved_model)
    print("Creating embeddings and uploading to Pinecone...")
    PineconeVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        index_name=resolved_index,
    )
    print("Embeddings successfully created and stored in Pinecone!")
    print(f"Total {len(documents)} documents uploaded to cloud.")
    return len(documents)


if __name__ == "__main__":
    upload_embeddings()
