import requests
import time
import csv

API_KEY = "YOUR_API_KEY"
AUTHOR_ID = "40356145"
BASE_URL = "https://api.semanticscholar.org/graph/v1"

headers = {
    "x-api-key": API_KEY,
    "User-Agent": "SurveyExtractor/1.0 (mailto:your@email.com)"
}

def get_all_author_papers(author_id):
    all_papers = []
    offset = 0
    limit = 100  # ✅ MAX allowed

    while True:
        url = f"{BASE_URL}/author/{author_id}/papers"
        params = {
            "limit": limit,
            "offset": offset,
            "fields": "paperId,title,year,venue,abstract,authors,citationCount"
        }

        response = requests.get(url, headers=headers, params=params)
        time.sleep(1)

        if response.status_code != 200:
            print("❌ Error:", response.status_code, response.text)
            break

        data = response.json().get("data", [])
        if not data:
            break

        all_papers.extend(data)
        print(f"Fetched {len(data)} papers (Total: {len(all_papers)})")

        if len(data) < limit:
            break

        offset += limit

    return all_papers


def extract_paper_info(papers):
    results = []
    for p in papers:
        results.append({
            "paperId": p.get("paperId"),
            "title": p.get("title"),
            "abstract": p.get("abstract"),
            "authors": "; ".join(a.get("name") for a in p.get("authors", [])),
            "citationCount": p.get("citationCount"),
            "venue": p.get("venue"),
            "year": p.get("year")
        })
    return results


def save_to_csv(data, filename="nima.csv"):
    if not data:
        print("No data to save.")
        return

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

    print(f"✅ CSV saved as {filename}")


if __name__ == "__main__":
    papers = get_all_author_papers(AUTHOR_ID)
    print(f"Total papers found: {len(papers)}")
    save_to_csv(extract_paper_info(papers))
