from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import chatbot
import create_embeddings
import extract_data_pdf


def test_extract_patient_info_parses_header():
    sample_text = (
        "Name : John Doe Collected : 01/01/2026 09:00 AM\n"
        "Age : 34\n"
        "Gender : Male\n"
        "Lab No. : LAB12345\n"
        "Report Status : Final\n"
    )
    info = extract_data_pdf.extract_patient_info(sample_text)
    assert info["name"] == "John Doe"
    assert info["age"] == "34"
    assert info["gender"] == "Male"
    assert info["lab_no"] == "LAB12345"
    assert info["report_status"] == "Final"


def test_extract_report_reads_all_pages():
    page_1 = SimpleNamespace(
        extract_text=lambda: "Name : Jane Roe\nAge : 28\nGender : Female\n",
        extract_words=lambda: [
            {"x0": 50, "top": 300, "text": "Hemoglobin"},
            {"x0": 300, "top": 300, "text": "13.5"},
            {"x0": 400, "top": 300, "text": "g/dL"},
            {"x0": 500, "top": 300, "text": "12.0-15.5"},
        ],
    )
    page_2 = SimpleNamespace(
        extract_text=lambda: "",
        extract_words=lambda: [
            {"x0": 50, "top": 300, "text": "WBC"},
            {"x0": 300, "top": 300, "text": "6.2"},
            {"x0": 400, "top": 300, "text": "10^3/uL"},
            {"x0": 500, "top": 300, "text": "4.0-11.0"},
        ],
    )

    class FakePDF:
        pages = [page_1, page_2]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    with (
        patch.object(Path, "is_file", return_value=True),
        patch("extract_data_pdf.pdfplumber.open", return_value=FakePDF()),
    ):
        report = extract_data_pdf.extract_report("dummy.pdf")

    assert report["patient_info"]["name"] == "Jane Roe"
    assert len(report["tests"]) == 2
    assert report["tests"][0]["bio_ref_interval"] == "12.0-15.5"
    assert report["tests"][1]["test_name"] == "WBC"


def test_build_documents_uses_bio_ref_interval_and_fallback():
    data = {
        "patient_info": {"name": "Jane Roe", "age": "28"},
        "tests": [
            {
                "test_name": "Hemoglobin",
                "result": "13.5",
                "units": "g/dL",
                "bio_ref_interval": "12.0-15.5",
            },
            {
                "test_name": "Glucose",
                "result": "95",
                "units": "mg/dL",
                "reference_range": "70-99",
            },
        ],
    }
    docs = create_embeddings.build_documents(data)
    assert len(docs) == 3
    assert "Reference Range: 12.0-15.5" in docs[1].page_content
    assert "Reference Range: 70-99" in docs[2].page_content


def test_extract_text_handles_string_and_list_blocks():
    assert chatbot.extract_text("  Hello world  ") == "Hello world"
    assert (
        chatbot.extract_text([{"text": "Part 1"}, {"text": "Part 2"}])
        == "Part 1 Part 2"
    )


def test_answer_question_chitchat_empty_and_rag():
    class EmptyRetriever:
        def invoke(self, _q):
            return []

    class EmptyStore:
        def as_retriever(self, **_kwargs):
            return EmptyRetriever()

    assert chatbot.answer_question("hi", EmptyStore(), None) == chatbot.CHITCHAT["hi"]
    assert "could not find relevant information" in chatbot.answer_question(
        "What is my hemoglobin?", EmptyStore(), None
    )

    class FakeRetriever:
        def invoke(self, _q):
            return [SimpleNamespace(page_content="Test: Hemoglobin\nResult: 13.5 g/dL")]

    class FakeStore:
        def as_retriever(self, **_kwargs):
            return FakeRetriever()

    class FakeLLM:
        def invoke(self, prompt):
            assert "13.5 g/dL" in prompt
            return SimpleNamespace(content="Your hemoglobin is 13.5 g/dL.")

    reply = chatbot.answer_question("What is my hemoglobin?", FakeStore(), FakeLLM())
    assert reply == "Your hemoglobin is 13.5 g/dL."


def test_create_clients_requires_api_keys(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="PINECONE_API_KEY"):
        chatbot.create_clients()
