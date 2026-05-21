import time
import json
import os
from preprocessing.preprocessing import TextPreprocessor

print("Loading dataset...")
filepath = "manhwa_data.json"
if not os.path.exists(filepath):
    print("Error: manhwa_data.json not found!")
    exit(1)

with open(filepath, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Loaded {len(data)} documents.")
preprocessor = TextPreprocessor()

print("Starting document preprocessing diagnostics...")
for i, item in enumerate(data):
    doc_id = item["id"]
    title = item["title"]
    synopsis = item["synopsis"]
    
    print(f"[{i+1}/{len(data)}] Preprocessing ID: {doc_id} - '{title}'...")
    raw_text = (title + " ") * 5 + synopsis
    
    start_time = time.time()
    folded, tokens, clean, stemmed = preprocessor.preprocess_text(raw_text)
    duration = time.time() - start_time
    
    print(f"    -> Done in {duration:.4f}s. Tokens: {len(tokens)} -> Stemmed: {len(stemmed)}")
    
print("All documents preprocessed successfully!")
