import os
import argparse
import requests
from bs4 import BeautifulSoup
import re

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def fetch_html(url: str) -> str:
    """Download HTML from a URL."""
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return resp.text

def html_to_markdown(html: str) -> str:
    """Convert HTML content to Markdown-style text."""
    soup = BeautifulSoup(html, "lxml")
    
    # Fandom article content
    content = soup.find("div", class_="mw-parser-output")
    if not content:
        content = soup  # fallback

    # Remove scripts and styles
    for tag in content(["script", "style", "noscript"]):
        tag.decompose()

    md_lines = []

    # Iterate over **top-level children only** to avoid text merging
    for element in content.find_all(recursive=False):
        if element.name in ["h1", "h2", "h3", "h4"]:
            level = int(element.name[1])
            md_lines.append(f"{'#' * level} {element.get_text(strip=True)}\n")
        elif element.name == "p":
            text = element.get_text(" ", strip=True)  # join inline text with spaces
            if text:
                md_lines.append(text + "\n")
        elif element.name in ["ul", "ol"]:
            for li in element.find_all("li", recursive=False):
                md_lines.append(f"- {li.get_text(' ', strip=True)}\n")
        elif element.name in ["pre", "blockquote"]:
            text = element.get_text(" ", strip=True)
            if text:
                md_lines.append(text + "\n")
        # You can add more block elements if needed

    return "\n".join(md_lines)

def safe_filename(name: str) -> str:
    """Normalize a string into a safe filename."""
    name = re.sub(r'[<>:"/\\|?*\s]+', '_', name)
    name = re.sub(r'_+', '_', name)
    return name.strip('_')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urls_file", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.urls_file, encoding="utf-8") as f:
        urls = [line.strip() for line in f if line.strip()]

    num_digits = len(str(len(urls)))

    for i, url in enumerate(urls, start=1):
        print(f"[INFO] Fetching {url}")
        try:
            html = fetch_html(url)
            md_text = html_to_markdown(html)

            # Extract title from URL and decode
            title = requests.utils.unquote(url.split("/")[-1])
            filename = f"{str(i).zfill(num_digits)}_{safe_filename(title)}.md"
            path = os.path.join(args.output_dir, filename)

            with open(path, "w", encoding="utf-8") as f:
                f.write(md_text)

            print(f"[OK] Saved → {filename}")

        except Exception as ex:
            print(f"[FAIL] {url}: {ex}")

if __name__ == "__main__":
    main()