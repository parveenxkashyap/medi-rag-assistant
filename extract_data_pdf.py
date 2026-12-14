import json
from pathlib import Path
import re

import pdfplumber


TEST_COL_END = 272
RESULTS_COL_END = 385
UNITS_COL_END = 484
TABLE_START_Y = 238
TABLE_END_Y = 678
ROW_THRESHOLD = 10
SKIP_HEADERS = {"TestName", "Results", "Units", "Bio.Ref.Interval"}


def _search_field(regex: str, text: str) -> str:
    match = re.search(regex, text, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def extract_patient_info(page_text: str) -> dict[str, str]:
    """Extract patient metadata from the report header text."""
    return {
        "name": _search_field(r"Name\s*:\s*(.*)", page_text).split("Collected")[0].strip(),
        "age": _search_field(r"Age\s*:\s*(\d+)", page_text),
        "gender": _search_field(r"Gender\s*:\s*([A-Za-z]+)", page_text),
        "lab_no": _search_field(r"Lab\s*No\.\s*:\s*([A-Za-z0-9]+)", page_text),
        "collected": _search_field(r"Collected\s*:\s*([\d:/AMPamp\s]+)", page_text),
        "received": _search_field(r"Received\s*:\s*([\d:/AMPamp\s]+)", page_text),
        "reported": _search_field(r"Reported\s*:\s*([\d:/AMPamp\s]+)", page_text),
        "report_status": _search_field(r"Report\s*Status\s*:\s*([A-Za-z]+)", page_text),
    }


def extract_tests_from_page(page) -> list[dict[str, str]]:
    """Extract structured test rows from a single pdfplumber page."""
    words = page.extract_words()
    rows: dict[float, dict[str, str]] = {}

    for word in words:
        top = word["top"]
        if not (TABLE_START_Y <= top <= TABLE_END_Y):
            continue

        word_text = word["text"]
        if word_text in SKIP_HEADERS:
            continue

        row_key = next(
            (existing_y for existing_y in rows if abs(top - existing_y) < ROW_THRESHOLD),
            top,
        )
        if row_key not in rows:
            rows[row_key] = {"test_name": "", "result": "", "units": "", "interval": ""}

        x0 = word["x0"]
        if x0 < TEST_COL_END:
            rows[row_key]["test_name"] += " " + word_text
        elif x0 < RESULTS_COL_END:
            rows[row_key]["result"] += " " + word_text
        elif x0 < UNITS_COL_END:
            rows[row_key]["units"] += " " + word_text
        else:
            rows[row_key]["interval"] += " " + word_text

    tests: list[dict[str, str]] = []
    for row_y in sorted(rows):
        row = rows[row_y]
        test_name = row["test_name"].strip()
        if test_name and not test_name.startswith("(") and "LIVERPANEL" not in test_name:
            tests.append(
                {
                    "test_name": test_name,
                    "result": row["result"].strip(),
                    "units": row["units"].strip(),
                    "bio_ref_interval": row["interval"].strip(),
                }
            )
    return tests


def extract_report(pdf_path: str | Path) -> dict:
    """Extract patient info and lab test results across all pages of a PDF report."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    data: dict = {"patient_info": {}, "tests": []}
    with pdfplumber.open(path) as pdf:
        for index, page in enumerate(pdf.pages):
            if index == 0:
                page_text = page.extract_text() or ""
                data["patient_info"] = extract_patient_info(page_text)
            data["tests"].extend(extract_tests_from_page(page))
    return data


def save_report(data: dict, output_path: str | Path = "final_output.json") -> None:
    """Write extracted report JSON using UTF-8 encoding."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    report = extract_report("input/file.pdf")
    save_report(report, "final_output.json")
    print("Done!")
    print(json.dumps(report, indent=4))
