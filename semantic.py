import requests
import time
import csv

API_KEY = "bTfTpZDCqB6NtYTn3WUyc7TyGaGLBLuygGhwXkGd"   # Your API key
AUTHOR_ID = "40356145"                               # Semantic Scholar Author ID
BASE_URL = "https://api.semanticscholar.org/graph/v1"

headers = {"x-api-key": API_KEY}

def get_all_author_papers(author_id):
    all_papers = []
    offset = 0
    limit = 1000

    while True:
        url = f"{BASE_URL}/author/{author_id}/papers"
        params = {
            "limit": limit,
            "offset": offset,
            "fields": "title,year,venue,abstract,authors,citationCount,references"
        }

        response = requests.get(url, headers=headers, params=params)
        time.sleep(1)  # avoid hitting rate limits

        if response.status_code != 200:
            print("Error:", response.text)
            break

        data = response.json().get("data", [])
        if not data:
            print("✅ No more papers found, stopping.")
            break

        all_papers.extend(data)
        print(f"Fetched {len(data)} papers (Total so far: {len(all_papers)})")

        # Stop if less than limit (means last page)
        if len(data) < limit:
            break

        offset += limit  # move to next page

    return all_papers


def extract_paper_info(papers):
    results = []

    for p in papers:
        references_raw = p.get("references", [])
        references_clean = []

        if isinstance(references_raw, list):
            for r in references_raw:
                pid = r.get("paperId")
                if pid:
                    references_clean.append(pid)

        info = {
            "id": p.get("paperId"),
            "title": p.get("title"),
            "abstract": p.get("abstract"),
            "authors": "; ".join([a.get("name") for a in p.get("authors", [])]),
            "citationCount": p.get("citationCount"),
            "references": "; ".join(references_clean),
            "venue": p.get("venue"),
            "year": p.get("year")
        }
        results.append(info)

    return results


def save_to_csv(data, filename="nima.csv"):
    if not data:
        print("No data to save.")
        return

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

    print(f"✅ CSV saved successfully as {filename}")


if __name__ == "__main__":
    papers = get_all_author_papers(AUTHOR_ID)
    print(f"Total papers found: {len(papers)}")

    final_data = extract_paper_info(papers)
    save_to_csv(final_data)
