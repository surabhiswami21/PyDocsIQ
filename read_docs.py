
from pathlib import Path

# Documentation file ka path
file_path = Path("docs/introduction.rst")

# File read karo
if file_path.exists():
    content = file_path.read_text(encoding="utf-8")

    print("Total characters:", len(content))
    print("\nFirst 1000 characters:\n")
    print(content[:1000])
else:
    print("Documentation file not found!")
