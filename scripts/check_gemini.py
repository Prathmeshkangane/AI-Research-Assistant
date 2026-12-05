import os
from dotenv import load_dotenv
load_dotenv()
import google.generativeai as genai

genai.configure(api_key=os.environ["GEMINI_API_KEY"])  # use your actual env var name

print("Models your key can use for generateContent:")
for m in genai.list_models():
    if "generateContent" in m.supported_generation_methods:
        print(" ", m.name)

import sys
model_name = sys.argv[1] if len(sys.argv) > 1 else "gemini-2.5-flash"
try:
    r = genai.GenerativeModel(model_name).generate_content("Say OK")
    print(model_name, "->", r.text)
except Exception as e:
    print(model_name, "FAILED ->", repr(e)[:400])