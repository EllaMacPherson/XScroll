import os
from datetime import datetime, timedelta, timezone
import requests
from google import genai
from google.genai import errors

X_LIST_ID = "2135621377998913916"
X_BEARER_TOKEN = os.environ["X_BEARER_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
NTFY_TOPIC = os.environ["NTFY_TOPIC"]

# Max posts to fetch per run (keeps X API cost low: 40 posts ≈ $0.20/run)
MAX_RESULTS = 40
LOOKBACK_HOURS = 15


def fetch_list_posts() -> list[dict]:
    url = f"https://api.x.com/2/lists/{X_LIST_ID}/tweets"
    headers = {"Authorization": f"Bearer {X_BEARER_TOKEN}"}
    params = {
        "max_results": MAX_RESULTS,
        "tweet.fields": "created_at,public_metrics,author_id",
        "expansions": "author_id",
        "user.fields": "username,name",
    }

    resp = requests.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    tweets = payload.get("data", [])
    users = {
        u["id"]: u["username"]
        for u in payload.get("includes", {}).get("users", [])
    }

    cutoff = datetime.now(timezone.utc) - timedelta(hours=LOOKBACK_HOURS)
    recent_posts = []

    for t in tweets:
        created_at = datetime.fromisoformat(t["created_at"].replace("Z", "+00:00"))
        if created_at < cutoff:
            continue

        metrics = t.get("public_metrics", {})
        engagement = (
            metrics.get("like_count", 0)
            + metrics.get("retweet_count", 0) * 2
            + metrics.get("reply_count", 0)
        )
        username = users.get(t["author_id"], "unknown")

        recent_posts.append({
            "author": f"@{username}",
            "text": t["text"].replace("\n", " "),
            "engagement": engagement,
            "url": f"https://x.com/{username}/status/{t['id']}",
        })

    # Sort highest engagement first
    recent_posts.sort(key=lambda x: x["engagement"], reverse=True)
    return recent_posts

MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

def summarize_posts(posts: list[dict]) -> str:
    if not posts:
        return "No new posts in your X list over the last 15 hours."

    formatted_feed = "\n".join(
        f"- {p['author']} (score: {p['engagement']}): {p['text']} [Link]({p['url']})"
        for p in posts
    )

    prompt = f"""You are a sharp, no-fluff news editor summarizing my curated X feed from the last 15 hours.

Instructions:
1. Group related posts into 3–5 key themes or takeaways, ordered from most important to least important.
2. Make sure one theme is always AI or AI adjacent. Boost Sam altman posts, anthropic, and all recent news regarding to AI, RSI, or AGI as top priority. Go into the most detail on this section.
2. Ignore low-signal banter, promos, or one-word replies.
3. For each takeaway, write 1–2 concise sentences and include the clickable Markdown link(s) to the best source post(s).
4. Keep the entire response under 7,000 characters so it reads concisely but detailed.

Posts:
{formatted_feed}
"""

    client = genai.Client(api_key=GEMINI_API_KEY)
    last_error = None

    for model_name in MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            print(f"Summarized using {model_name}.")
            return response.text.strip()
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504):
                print(f"{model_name} unavailable ({e.code}), trying next model...")
                last_error = e
                continue
            raise

    raise last_error


def send_ntfy(summary: str) -> None:
    resp = requests.post(
        f"https://ntfy.sh/{NTFY_TOPIC}",
        data=summary.encode("utf-8"),
        headers={
            "Title": "X Feed Digest",
            "Markdown": "yes",
            "Tags": "newspaper",
        },
        timeout=30,
    )
    resp.raise_for_status()


def main():
    posts = fetch_list_posts()
    print(f"Fetched {len(posts)} recent posts.")
    summary = summarize_posts(posts)
    send_ntfy(summary)
    print("Digest sent to ntfy.")


if __name__ == "__main__":
    main()
