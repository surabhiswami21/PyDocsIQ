
import json
from pathlib import Path

import requests

# Select Python documentation version
PYTHON_VERSION = "3.14.0"
GITHUB_TAG = f"v{PYTHON_VERSION}"

BASE_URL = (
    f"https://raw.githubusercontent.com/python/cpython/"
    f"{GITHUB_TAG}/Doc"
)

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs" / f"python-{PYTHON_VERSION}"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "tutorial/introduction.rst",
    "tutorial/controlflow.rst",
]

metadata = {
    "python_version": PYTHON_VERSION,
    "github_tag": GITHUB_TAG,
    "documents": [],
}

for file_path in FILES:
    url = f"{BASE_URL}/{file_path}"

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        local_path = DOCS_DIR / Path(file_path).name
        local_path.write_text(response.text, encoding="utf-8")

        metadata["documents"].append({
            "source": file_path,
            "local_file": str(local_path),
            "url": url,
        })

        print(f"Downloaded: {local_path}")

    except requests.RequestException as error:
        print(f"Failed: {file_path}")
        print("Reason:", error)

metadata_file = DOCS_DIR / "metadata.json"

metadata_file.write_text(
    json.dumps(metadata, indent=4),
    encoding="utf-8"
)

print("\nDocumentation fetching completed!")
print("Python version:", PYTHON_VERSION)
print("Saved directory:", DOCS_DIR)
