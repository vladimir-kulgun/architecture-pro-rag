import requests
from urllib.parse import urlparse

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Referer": "https://www.google.com/",
}

page_url = "https://lotr.fandom.com/ru/wiki/Фродо_Бэггинс"

parsed = urlparse(page_url)
base = f"{parsed.scheme}://{parsed.netloc}"
title = parsed.path.rstrip("/").split("/")[-1]

api_url = (
    f"{base}/api.php"
    f"?action=query"
    f"&titles={title}"
    f"&prop=revisions"
    f"&rvprop=content"
    f"&rvslots=main"
    f"&format=json"
    f"&formatversion=2"
)

print(f"API URL: {api_url}\n")

session = requests.Session()
session.headers.update(HEADERS)

resp = session.get(api_url, timeout=15)

print(f"Status code : {resp.status_code}")
print(f"Content-Type: {resp.headers.get('Content-Type')}")
print(f"Redirected  : {resp.url if resp.url != api_url else 'No'}")
print(f"\n--- Response body (first 1000 chars) ---\n")
print(repr(resp.text[:1000]))