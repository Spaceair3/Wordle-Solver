from http.cookiejar import CookieJar
from json import dump, load
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import HTTPCookieProcessor, Request, build_opener
from re import findall, search
from pathlib import Path
import numpy as np

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

CURRENT_DIR = Path(__file__).resolve().parent
OPENER = build_opener(HTTPCookieProcessor(CookieJar()))
POWERS_OF_3 = np.array([81, 27, 9, 3, 1], dtype=np.uint8)

def fetch_content(url):
    req = Request(url, headers=HEADERS)
    with OPENER.open(req, timeout=15) as response:
        return response.read().decode("utf-8", errors="ignore")


def fetch_guess_pool():
    wordle_url = "https://www.nytimes.com/games/wordle/index.html"
    try:
        html = fetch_content(wordle_url)
        scripts = findall(r'<script[^>]+src=["\']([^"\']+\.js[^"\']*)["\']', html)
        scripts.sort(key=lambda s: "wordle" not in s.lower())

        for script in scripts:
            url = urljoin(wordle_url, script)
            script_js = fetch_content(url)
            match = search(r'\[(?:"[a-z]{5}",){5000,}"[a-z]{5}"\]', script_js)
            if match:
                guess_pool = sorted(set(findall(r'"([a-z]{5})"', match.group(0))))
                with open(CURRENT_DIR / "WordleGuessPool.json", "w") as f:
                    dump(guess_pool, f, indent=4)
                print(f"Guess pool ({len(guess_pool)} words) fetched from '{url}' and saved to 'WordleGuessPool.json'")
                return guess_pool
    except (HTTPError, URLError) as e:
        print(f"NYT blocked direct request ({e}). Using existing local 'WordleGuessPool.json'...")

    if os.path.exists(CURRENT_DIR / "WordleGuessPool.json"):
        with open(CURRENT_DIR / "WordleGuessPool.json", "r") as f:
            guess_pool = load(f)
        print(f"Loaded {len(guess_pool)} words from existing 'WordleGuessPool.json'")
        return guess_pool

    raise RuntimeError("Could not fetch guess pool from NYT and no local backup exists.")


def fetch_answer_pool(guess_pool=None):
    if guess_pool is None:
        with open(CURRENT_DIR / "WordleGuessPool.json", "r") as f:
            guess_pool = load(f)

    guess_set = set(guess_pool)
    bot_url = "https://www.nytimes.com/interactive/2022/upshot/wordle-bot.html"
    pattern = r'\{(?:\s*["\']?[a-z]{5}["\']?\s*:\s*\[\s*["\'][^"\']*["\']\s*,\s*\d+\s*\]\s*,){2000,}\s*["\']?[a-z]{5}["\']?\s*:\s*\[\s*["\'][^"\']*["\']\s*,\s*\d+\s*\]\s*\}'

    try:
        html = fetch_content(bot_url)
        sources = [(bot_url, html)]
        scripts = findall(r'<script[^>]+src=["\']([^"\']+\.js[^"\']*)["\']', html)
        scripts.sort(key=lambda s: "wordle" not in s.lower())
        for script in scripts:
            js_url = urljoin(bot_url, script)
            sources.append((js_url, fetch_content(js_url)))

        for source_url, content in sources:
            blocks = findall(pattern, content)
            if blocks:
                latest_block = max(blocks, key=len)
                answer_pool = sorted({
                    w for w in findall(r'["\']?([a-z]{5})["\']?\s*:\s*\[', latest_block)
                    if w in guess_set
                })
                with open(CURRENT_DIR / "WordleAnswerPool.json", "w") as f:
                    dump(answer_pool, f, indent=4)
                print(f"Answer pool ({len(answer_pool)} words) fetched from '{source_url}' and saved to 'WordleAnswerPool.json'")
                return answer_pool
    except (HTTPError, URLError) as e:
        print(f"NYT blocked WordleBot request ({e}). Using existing local 'WordleAnswerPool.json'...")

    if os.path.exists(CURRENT_DIR / "WordleAnswerPool.json"):
        with open(CURRENT_DIR / "WordleAnswerPool.json", "r") as f:
            answer_pool = load(f)
        print(f"Loaded {len(answer_pool)} words from existing 'WordleAnswerPool.json'")
        return answer_pool

    raise RuntimeError("Could not fetch answer pool from WordleBot and no local backup exists.")


def build_feedback_matrix(guess_pool, answer_pool):
    print("Building feedback lookup matrix...")
    guesses = np.array([[ord(char) - 97 for char in word] for word in guess_pool], dtype=np.uint8)
    answers = np.array([[ord(char) - 97 for char in word] for word in answer_pool], dtype=np.uint8)

    num_guesses = len(guess_pool)
    num_answers = len(answer_pool)
    matrix = np.zeros((num_guesses, num_answers), dtype=np.uint8)

    for g_idx in range(num_guesses):
        g = guesses[g_idx]
        fb = np.zeros((num_answers, 5), dtype=np.uint8)
        used = np.zeros((num_answers, 5), dtype=bool)

        exact = (answers == g)
        fb[exact] = 2
        used[exact] = True

        for i in range(5):
            need_yellow = (fb[:, i] == 0)
            matches = (answers == g[i]) & (~used) & need_yellow[:, None]
            has_match = np.any(matches, axis=1)
            if np.any(has_match):
                first_col = np.argmax(matches[has_match], axis=1)
                rows = np.nonzero(has_match)[0]
                fb[rows, i] = 1
                used[rows, first_col] = True

        matrix[g_idx] = fb @ POWERS_OF_3

    np.save(CURRENT_DIR / "FeedbackMatrix.npy", matrix)
    print(f"Saved feedback matrix {matrix.shape} to 'FeedbackMatrix.npy'")

guess_pool = fetch_guess_pool()
answer_pool = fetch_answer_pool(guess_pool)
build_feedback_matrix(guess_pool, answer_pool)
print("Data fetching and matrix build complete.")
