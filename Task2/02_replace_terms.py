import os
import re
import json
import argparse

# ---- Command-line arguments ----
parser = argparse.ArgumentParser(description="Replace terms in files from JSON and save to another folder.")
parser.add_argument("SOURCE_FOLDER", help="Folder with original files")
parser.add_argument("DEST_FOLDER", help="Folder to save processed files")
parser.add_argument("TERMS_FILE", help="JSON file with terms to replace")
args = parser.parse_args()

SOURCE_FOLDER = args.SOURCE_FOLDER
DEST_FOLDER = args.DEST_FOLDER
TERMS_FILE = args.TERMS_FILE
ENCODING = "utf-8"  # adjust if needed

# ---- Load terms from JSON ----
with open(TERMS_FILE, "r", encoding=ENCODING) as f:
    terms_dict = json.load(f)

# Sort terms by length of original term, longest first
terms = sorted(terms_dict.items(), key=lambda x: len(x[0]), reverse=True)

# Precompile regex patterns for whole-word matching
patterns = [(re.compile(r'\b' + re.escape(original) + r'\b'), replacement)
            for original, replacement in terms]

# ---- Process files ----
for root, _, files in os.walk(SOURCE_FOLDER):
    for file in files:
        source_path = os.path.join(root, file)
        
        # Compute destination path
        relative_path = os.path.relpath(source_path, SOURCE_FOLDER)
        dest_path = os.path.join(DEST_FOLDER, relative_path)
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)

        # Read original file
        with open(source_path, "r", encoding=ENCODING) as f:
            content = f.read()

        # Replace each term using regex
        for pattern, replacement in patterns:
            content = pattern.sub(replacement, content)

        # Save to destination folder
        with open(dest_path, "w", encoding=ENCODING) as f:
            f.write(content)

print(f"Replacement complete! Files saved in: {DEST_FOLDER}")