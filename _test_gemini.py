"""Gemini API diagnostic — tests multiple models to find which one works."""
from pathlib import Path
from google import genai

key = ""
for line in Path(".env").read_text(encoding="utf-8").splitlines():
    if line.startswith("GEMINI_API_KEY="):
        key = line.split("=", 1)[1].strip().strip('"').strip("'")
        break

print(f"Key loaded : {'YES (' + key[:10] + '...)' if key else 'NO'}")

client = genai.Client(api_key=key)

# Try multiple models
models = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-flash-8b",
    "gemini-1.5-pro",
]

working_model = None
for model in models:
    try:
        r = client.models.generate_content(model=model, contents="Say: OK")
        print(f"  ✓ {model} — WORKS  → '{r.text.strip()}'")
        if working_model is None:
            working_model = model
    except Exception as e:
        err = str(e)[:120]
        print(f"  ✗ {model} — {err}")

print()
if working_model:
    print(f"RESULT: Use model = '{working_model}'")
else:
    print("RESULT: No model worked — check API key and billing at https://aistudio.google.com")
