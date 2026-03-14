import os
import re
import time
import random
import argparse
from urllib.parse import urlparse

import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
    "Referer": "https://www.google.com/",
}

session = requests.Session()
session.headers.update(HEADERS)


def wiki_api_url(page_url: str) -> tuple[str, str]:
    """
    Convert a Fandom wiki page URL to a MediaWiki API request URL.
    Returns (api_url, title).

    Fandom URLs follow two patterns:
      https://lotr.fandom.com/wiki/Frodo        -> api at /api.php
      https://lotr.fandom.com/ru/wiki/Frodo     -> api at /ru/api.php
    """
    parsed = urlparse(page_url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    title = parsed.path.rstrip("/").split("/")[-1]

    # Extract optional language prefix: /ru/wiki/... -> /ru
    parts = parsed.path.strip("/").split("/")  # e.g. ['ru', 'wiki', 'Фродо_Бэггинс']
    if len(parts) >= 2 and parts[1] == "wiki":
        lang_prefix = f"/{parts[0]}"  # e.g. '/ru'
    else:
        lang_prefix = ""              # English wiki: /wiki/Frodo

    api_url = (
        f"{base}{lang_prefix}/api.php"
        f"?action=query"
        f"&titles={title}"
        f"&prop=revisions"
        f"&rvprop=content"
        f"&rvslots=main"
        f"&format=json"
        f"&formatversion=2"
    )
    return api_url, title


def fetch_wikitext(page_url: str) -> tuple[str, str]:
    """
    Fetch raw wikitext for a Fandom page via the MediaWiki API.
    Returns (wikitext, title).
    Raises ValueError if the page is missing or the response is unexpected.
    """
    api_url, title = wiki_api_url(page_url)

    time.sleep(random.uniform(1.5, 3.5))  # polite delay between requests
    resp = session.get(api_url, timeout=15)
    resp.raise_for_status()

    data = resp.json()
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        raise ValueError("Empty pages in API response")

    page = pages[0]
    if page.get("missing"):
        raise ValueError(f"Page not found: {title}")

    wikitext = page["revisions"][0]["slots"]["main"]["content"]
    # Use the canonical title returned by the API if available
    canonical_title = page.get("title", requests.utils.unquote(title))
    return wikitext, canonical_title


def wikitext_to_markdown(wikitext: str) -> str:
    """
    Convert raw wikitext to a clean, readable Markdown-style plain text.
    Handles the most common wiki constructs; exotic templates are stripped.
    """
    text = wikitext

    # Remove noise sections (and everything after the first match)
    _noise = ["Галерея", "Появления", "Родословная", "Примечания"]
    _noise_pat = r"==\s*(?:" + "|".join(_noise) + r")\s*==.*"
    text = re.sub(_noise_pat, "", text, flags=re.DOTALL)

    # Remove <ref>...</ref> footnotes (multiline)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^/]*/?>", "", text)  # self-closing refs

    # Remove HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

    # Remove {{...}} templates (up to 3 levels of nesting)
    for _ in range(3):
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)

    # Remove [[File:...]] and [[Image:...]] embeds (may contain nested [[ ]])
    text = re.sub(r"\[\[(?:File|Image|Файл|Изображение):[^\]]*\]\]", "", text, flags=re.IGNORECASE)

    # Convert [[link|label]] → label, [[link]] → link
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)

    # Convert [url label] → label (external links)
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    # Remove bare external links with no label
    text = re.sub(r"\[https?://\S+\]", "", text)

    # Convert wiki headings → Markdown headings
    for level in range(6, 0, -1):  # process deepest first
        marker = "=" * level
        text = re.sub(
            rf"^{marker}([^=\n]+){marker}\s*$",
            lambda m, l=level: f"{'#' * l} {m.group(1).strip()}",
            text,
            flags=re.MULTILINE,
        )

    # Bold/italic
    text = re.sub(r"'{3}(.+?)'{3}", r"**\1**", text)   # bold
    text = re.sub(r"'{2}(.+?)'{2}", r"*\1*", text)     # italic

    # Tables — strip entirely (too complex to render cleanly as plain text)
    text = re.sub(r"^\{\|.*?^\|\}", "", text, flags=re.DOTALL | re.MULTILINE)

    # Remove remaining HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Collapse excess blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def safe_filename(name: str) -> str:
    """Normalize a string into a safe filename."""
    name = re.sub(r'[<>:"/\\|?*\s]+', "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def unique_path(directory: str, filename: str) -> str:
    """Return a collision-free file path, appending _2, _3 … as needed."""
    base, ext = os.path.splitext(filename)
    candidate = os.path.join(directory, filename)
    counter = 2
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{base}_{counter}{ext}")
        counter += 1
    return candidate


def main():
    parser = argparse.ArgumentParser(
        description="Download Fandom wiki pages as Markdown text files via the MediaWiki API."
    )
    parser.add_argument("--urls_file", required=True, help="Path to a plain-text file with one URL per line.")
    parser.add_argument("--output_dir", required=True, help="Directory where .md files will be saved.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.urls_file, encoding="utf-8") as f:
        urls = [line.strip() for line in f if line.strip()]

    num_digits = len(str(len(urls)))

    for i, url in enumerate(urls, start=1):
        print(f"[INFO] Fetching {url}")
        try:
            wikitext, title = fetch_wikitext(url)
            md_text = wikitext_to_markdown(wikitext)

            filename = f"{str(i).zfill(num_digits)}_{safe_filename(title)}.md"
            path = unique_path(args.output_dir, filename)

            with open(path, "w", encoding="utf-8") as out_f:
                out_f.write(md_text)

            print(f"[OK] Saved → {os.path.basename(path)}")

        except Exception as ex:
            print(f"[FAIL] {url}: {ex}")


if __name__ == "__main__":
    main()