from pathlib import Path
text = Path("puter.js").read_text(encoding="utf-8", errors="ignore")
needle = "=X=>"
print(text.find(needle))
needle = "=X)"
print(text.find(needle))
needle = " X="
print(text.find(needle))
needle = " X="
print(text.find(needle))
