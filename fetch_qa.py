#!/usr/bin/env python3
"""
Fetch QA pairs from Wikipedia Portal:Current_events subpages (March-June 2026).
Generates single-hop QA pairs verified against Wikipedia article lead sections.
"""

import json
import re
import time
import urllib.request
import urllib.parse
import urllib.error
from typing import Optional

HEADERS = {"User-Agent": "WikiQA-Eval/0.1 (research dataset; contact: wikiqa@example.org)"}
SLEEP_SEC = 1.6

def fetch_url(url: str) -> Optional[dict]:
    """Fetch a URL and return parsed JSON, or None on error."""
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 429:
            print(f"  [429 rate-limited] {url}", flush=True)
        else:
            print(f"  [HTTP {e.code}] {url}", flush=True)
        return None
    except Exception as ex:
        print(f"  [Error fetching {url}]: {ex}", flush=True)
        return None

def fetch_portal_wikitext(date_str: str) -> Optional[str]:
    """Fetch wikitext for Portal:Current_events/YYYY_Month_DD."""
    page = f"Portal:Current_events/{date_str}"
    url = (
        "https://en.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode({
            "action": "parse",
            "page": page,
            "prop": "wikitext",
            "format": "json",
        })
    )
    data = fetch_url(url)
    if not data:
        return None
    try:
        return data["parse"]["wikitext"]["*"]
    except (KeyError, TypeError):
        return None

def fetch_article_lead(title: str) -> Optional[str]:
    """Fetch the plain-text lead section of a Wikipedia article."""
    url = (
        "https://en.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode({
            "action": "query",
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exsectionformat": "wiki",
            "redirects": 1,
            "titles": title,
            "format": "json",
        })
    )
    data = fetch_url(url)
    if not data:
        return None
    try:
        pages = data["query"]["pages"]
        page = next(iter(pages.values()))
        if "missing" in page:
            return None
        return page.get("extract", "")
    except (KeyError, TypeError):
        return None

# ─── Wikitext parsers ────────────────────────────────────────────────────────

def extract_section(wikitext: str, section_name: str) -> str:
    """Extract the content of a named section (between == headings)."""
    # Match section header (with optional whitespace / extra =)
    pattern = rf"==+\s*{re.escape(section_name)}\s*==+(.*?)(?===|\Z)"
    m = re.search(pattern, wikitext, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    return ""

def extract_wikilinks(text: str) -> list[str]:
    """Return all [[Article]] titles from wikitext (no pipe aliases)."""
    links = re.findall(r"\[\[([^\]|#]+?)(?:\|[^\]]+)?\]\]", text)
    return [l.strip() for l in links if l.strip()]

def parse_deaths(wikitext: str, date_str: str) -> list[dict]:
    """Extract death candidates from a Portal page wikitext."""
    section = extract_section(wikitext, "Deaths")
    if not section:
        return []
    candidates = []
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("*"):
            continue
        links = extract_wikilinks(line)
        if not links:
            continue
        name = links[0]
        # Strip description noise
        if any(x in name.lower() for x in ["wikipedia", "category", "file", "portal"]):
            continue
        candidates.append({"article": name, "raw": line, "date": date_str, "category": "death"})
    return candidates

def parse_sports(wikitext: str, date_str: str) -> list[dict]:
    """Extract sports candidates from a Portal page wikitext."""
    section = extract_section(wikitext, "Sports")
    if not section:
        return []
    candidates = []
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("*"):
            continue
        links = extract_wikilinks(line)
        if not links:
            continue
        # Skip sub-sport headers / categories
        article = links[0]
        if any(x in article.lower() for x in ["wikipedia", "category", "file", "portal"]):
            continue
        candidates.append({"article": article, "raw": line, "date": date_str, "category": "sports"})
    return candidates

def parse_elections(wikitext: str, date_str: str) -> list[dict]:
    """Extract election candidates."""
    section = extract_section(wikitext, "Elections and referendums")
    if not section:
        section = extract_section(wikitext, "Elections")
    if not section:
        return []
    candidates = []
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("*"):
            continue
        links = extract_wikilinks(line)
        if not links:
            continue
        article = links[0]
        if any(x in article.lower() for x in ["wikipedia", "category", "file", "portal"]):
            continue
        candidates.append({"article": article, "raw": line, "date": date_str, "category": "election"})
    return candidates

def parse_releases(wikitext: str, date_str: str) -> list[dict]:
    """Extract notable releases (arts/media)."""
    for sec_name in ["Arts and culture", "Music", "Film", "Books", "Media"]:
        section = extract_section(wikitext, sec_name)
        if section:
            candidates = []
            for line in section.splitlines():
                line = line.strip()
                if not line.startswith("*"):
                    continue
                links = extract_wikilinks(line)
                if not links:
                    continue
                article = links[0]
                if any(x in article.lower() for x in ["wikipedia", "category", "file", "portal"]):
                    continue
                candidates.append({"article": article, "raw": line, "date": date_str, "category": "release"})
            if candidates:
                return candidates
    return []

# ─── QA generation ────────────────────────────────────────────────────────────

def make_death_qa(candidate: dict, lead: str, qid: str) -> Optional[dict]:
    """Generate a QA pair for a death entry."""
    name = candidate["article"]
    raw = candidate["raw"]
    date = candidate["date"]

    # Try to extract age from raw line: (age N) or aged N
    age_m = re.search(r"aged?\s+(\d+)", raw, re.IGNORECASE)
    if not age_m:
        age_m = re.search(r"\((\d{2,3})\)", raw)

    # Try to extract nationality/profession from raw
    # raw looks like: *[[Name]], nationality, description (age)
    desc_m = re.match(r"\*\[\[[^\]]+\]\],?\s*(.+)", raw)
    desc = desc_m.group(1).strip() if desc_m else ""

    # Clean wikilinks from description
    desc_clean = re.sub(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]", r"\1", desc)
    desc_clean = re.sub(r"[''']", "", desc_clean).strip().rstrip(",.")

    # Try to find death date in the lead
    death_date_m = re.search(
        r"(?:died|death)\s+(?:on\s+)?(\d{1,2}\s+\w+\s+\d{4}|\w+\s+\d{1,2},?\s+\d{4})",
        lead, re.IGNORECASE
    )

    # Strategy 1: ask what the person was known for / profession
    # Look for "was a/an" or "is a/an" in lead
    prof_m = re.search(
        r"(?:was|is)\s+(?:a|an)\s+([\w\s,]+?(?:politician|actor|actress|footballer|singer|musician|writer|author|director|artist|athlete|swimmer|runner|cyclist|boxer|wrestler|tennis|golfer|player|coach|manager|scientist|physicist|chemist|biologist|economist|philosopher|journalist|broadcaster|presenter|comedian|dancer|conductor|composer|painter|sculptor|architect|engineer|general|admiral|colonel|bishop|cardinal|priest|monk|nun|pope|president|prime minister|senator|governor|mayor|judge|lawyer|attorney|professor|chancellor|minister|secretary|ambassador|diplomat)[^,.\n]*)",
        lead, re.IGNORECASE
    )

    # Strategy 2: ask date of death (if clearly in lead)
    dob_m = re.search(
        r"born\s+(\d{1,2}\s+\w+\s+\d{4}|\w+\s+\d{1,2},?\s+\d{4})",
        lead, re.IGNORECASE
    )

    # Strategy 3: ask nationality/country
    nat_m = re.search(
        r"(?:was|is)\s+(?:a|an)\s+(\w+(?:[\-\s]\w+)?)\s+(?:\w+\s+)*(?:politician|actor|actress|footballer|singer|musician|writer|author|director|artist|athlete|player|coach|scientist|journalist|conductor|composer|painter|architect|engineer|judge|diplomat)",
        lead, re.IGNORECASE
    )

    if age_m:
        age = age_m.group(1)
        # Verify age appears in lead
        if age in lead:
            return {
                "qid": qid,
                "question": f"How old was {name} when they died?",
                "gold_answer": age,
                "qtype": "simple",
                "level": "easy",
                "category": "death",
                "source_article": name,
                "event_date": date,
            }

    if prof_m:
        profession = prof_m.group(1).strip().rstrip(",.")
        # Make sure it's concise
        if len(profession.split()) <= 6:
            return {
                "qid": qid,
                "question": f"What was {name}'s profession?",
                "gold_answer": profession,
                "qtype": "simple",
                "level": "easy",
                "category": "death",
                "source_article": name,
                "event_date": date,
            }

    # Fallback: ask what country they were from
    if nat_m:
        nationality = nat_m.group(1).strip()
        return {
            "qid": qid,
            "question": f"What was the nationality of {name}?",
            "gold_answer": nationality,
            "qtype": "simple",
            "level": "easy",
            "category": "death",
            "source_article": name,
            "event_date": date,
        }

    return None

def make_sports_qa(candidate: dict, lead: str, qid: str) -> Optional[dict]:
    """Generate a QA pair for a sports entry."""
    raw = candidate["raw"]
    date = candidate["date"]
    article = candidate["article"]

    # Clean wikilinks from raw
    raw_clean = re.sub(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]", r"\1", raw)
    raw_clean = re.sub(r"[*']", "", raw_clean).strip()

    # Try to extract a score
    score_m = re.search(r"(\d+)[–\-](\d+)", raw_clean)

    # Try to extract winner from "X defeats/beats/wins Y"
    win_m = re.search(
        r"([\w\s]+?)\s+(?:defeats?|beats?|wins?\s+(?:against|over)?|def\.)\s+([\w\s]+?)(?:\s+\d|,|\.|$)",
        raw_clean, re.IGNORECASE
    )

    # Try to extract championship/title
    title_m = re.search(
        r"wins?\s+(?:the\s+)?([\w\s]+?(?:Championship|Cup|Open|Grand Prix|Tour|Trophy|Medal|Title|League|Masters|Classic|Invitational|Bowl|Series)[^,.\n]*)",
        raw_clean, re.IGNORECASE
    )

    links = extract_wikilinks(raw)
    winner = links[0] if links else None

    if title_m and winner:
        title = title_m.group(1).strip()
        # Verify winner and title appear in lead
        if winner in lead or winner.split()[-1] in lead:
            return {
                "qid": qid,
                "question": f"Who won the {title}?",
                "gold_answer": winner,
                "qtype": "simple",
                "level": "easy",
                "category": "sports",
                "source_article": article,
                "event_date": date,
            }

    if score_m and win_m:
        winner_name = win_m.group(1).strip()
        loser_name = win_m.group(2).strip()
        score = score_m.group(0)
        if winner_name and loser_name and len(winner_name) < 50:
            return {
                "qid": qid,
                "question": f"What was the score when {winner_name} defeated {loser_name}?",
                "gold_answer": score,
                "qtype": "simple",
                "level": "easy",
                "category": "sports",
                "source_article": article,
                "event_date": date,
            }

    if win_m and winner:
        loser = win_m.group(2).strip()
        if loser and len(loser) < 50:
            return {
                "qid": qid,
                "question": f"Who did {winner} defeat in the event on {date}?",
                "gold_answer": loser,
                "qtype": "simple",
                "level": "easy",
                "category": "sports",
                "source_article": article,
                "event_date": date,
            }

    return None

def make_election_qa(candidate: dict, lead: str, qid: str) -> Optional[dict]:
    """Generate a QA pair for an election entry."""
    raw = candidate["raw"]
    date = candidate["date"]
    article = candidate["article"]

    raw_clean = re.sub(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]", r"\1", raw)
    raw_clean = re.sub(r"[*']", "", raw_clean).strip()

    links = extract_wikilinks(raw)

    # Try to find winner from lead
    # "X won", "X was elected", "X was re-elected"
    winner_m = re.search(
        r"([\w\s\-']+?)\s+(?:won|was elected|was re-elected|secured|claimed|took)\s",
        lead, re.IGNORECASE
    )
    # Or "elected X" pattern
    elected_m = re.search(
        r"elected\s+(?:as\s+)?(?:the\s+)?(president|prime minister|chancellor|governor|mayor|senator|mp|member)[^,.\n]*?\s+(?:of\s+[\w\s]+)?,?\s+([\w\s\-']+?)(?:\s+of|\s+from|,|\.|$)",
        lead, re.IGNORECASE
    )

    # Try: "X party won N seats"
    seats_m = re.search(r"([\w\s]+?)\s+(?:party\s+)?won\s+(\d+)\s+seats?", lead, re.IGNORECASE)

    # Try to find winner name from election article title pattern
    # E.g. "2026 French legislative election" -> who won
    if winner_m:
        winner = winner_m.group(1).strip().rstrip(",.")
        if 2 <= len(winner.split()) <= 5 and winner[0].isupper():
            return {
                "qid": qid,
                "question": f"Who won the {article}?",
                "gold_answer": winner,
                "qtype": "simple",
                "level": "easy",
                "category": "election",
                "source_article": article,
                "event_date": date,
            }

    if seats_m:
        party = seats_m.group(1).strip()
        seats = seats_m.group(2)
        return {
            "qid": qid,
            "question": f"How many seats did {party} win in the {article}?",
            "gold_answer": seats,
            "qtype": "simple",
            "level": "easy",
            "category": "election",
            "source_article": article,
            "event_date": date,
        }

    return None

def make_release_qa(candidate: dict, lead: str, qid: str) -> Optional[dict]:
    """Generate a QA pair for a release entry."""
    raw = candidate["raw"]
    date = candidate["date"]
    article = candidate["article"]

    raw_clean = re.sub(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]", r"\1", raw)
    raw_clean = re.sub(r"[*']", "", raw_clean).strip()

    # Film director
    dir_m = re.search(r"directed\s+by\s+([\w\s\-']+?)(?:,|\.|$)", lead, re.IGNORECASE)
    # Album by artist
    by_m = re.search(r"(?:album|EP|single|mixtape)\s+by\s+([\w\s\-'&]+?)(?:,|\.|$)", lead, re.IGNORECASE)
    # Book by author
    book_m = re.search(r"(?:novel|book|memoir|biography)\s+by\s+([\w\s\-']+?)(?:,|\.|$)", lead, re.IGNORECASE)
    # Release date
    rel_m = re.search(r"released\s+(?:on\s+)?(\w+\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+\w+\s+\d{4})", lead, re.IGNORECASE)

    if dir_m:
        director = dir_m.group(1).strip()
        if 1 <= len(director.split()) <= 4:
            return {
                "qid": qid,
                "question": f"Who directed {article}?",
                "gold_answer": director,
                "qtype": "simple",
                "level": "easy",
                "category": "release",
                "source_article": article,
                "event_date": date,
            }

    if by_m:
        artist = by_m.group(1).strip()
        if 1 <= len(artist.split()) <= 5:
            return {
                "qid": qid,
                "question": f"Who released {article}?",
                "gold_answer": artist,
                "qtype": "simple",
                "level": "easy",
                "category": "release",
                "source_article": article,
                "event_date": date,
            }

    if book_m:
        author = book_m.group(1).strip()
        if 1 <= len(author.split()) <= 4:
            return {
                "qid": qid,
                "question": f"Who wrote {article}?",
                "gold_answer": author,
                "qtype": "simple",
                "level": "easy",
                "category": "release",
                "source_article": article,
                "event_date": date,
            }

    return None

# ─── Main ─────────────────────────────────────────────────────────────────────

DATES = [
    # March
    "2026_March_01", "2026_March_05", "2026_March_10", "2026_March_16",
    "2026_March_22", "2026_March_28",
    # April
    "2026_April_03", "2026_April_08", "2026_April_15", "2026_April_20",
    "2026_April_25",
    # May
    "2026_May_02", "2026_May_08", "2026_May_14", "2026_May_20",
    "2026_May_26",
    # June
    "2026_June_02", "2026_June_06", "2026_June_10",
]

def date_str_to_iso(date_str: str) -> str:
    """Convert '2026_March_01' to '2026-03-01'."""
    months = {
        "January": "01", "February": "02", "March": "03", "April": "04",
        "May": "05", "June": "06", "July": "07", "August": "08",
        "September": "09", "October": "10", "November": "11", "December": "12",
    }
    parts = date_str.split("_")
    year, month_name, day = parts[0], parts[1], parts[2]
    return f"{year}-{months.get(month_name, '00')}-{day}"

def main():
    qa_pairs = []
    qid_counter = 7  # start at post2026_007
    seen_articles = set()

    death_count = 0
    sports_count = 0
    election_count = 0
    release_count = 0

    TARGET_DEATHS = 8
    TARGET_SPORTS = 8
    TARGET_ELECTIONS = 4
    TARGET_RELEASES = 4

    for date_str in DATES:
        iso_date = date_str_to_iso(date_str)
        print(f"\n[Fetching portal page: {date_str}]", flush=True)
        wikitext = fetch_portal_wikitext(date_str)
        time.sleep(SLEEP_SEC)

        if not wikitext:
            print(f"  [Skipping {date_str} — no wikitext]", flush=True)
            continue

        # Collect candidates per category
        all_candidates = []

        if death_count < TARGET_DEATHS:
            deaths = parse_deaths(wikitext, iso_date)
            print(f"  Deaths candidates: {len(deaths)}", flush=True)
            all_candidates.extend(deaths)

        if sports_count < TARGET_SPORTS:
            sports = parse_sports(wikitext, iso_date)
            print(f"  Sports candidates: {len(sports)}", flush=True)
            all_candidates.extend(sports)

        if election_count < TARGET_ELECTIONS:
            elections = parse_elections(wikitext, iso_date)
            print(f"  Election candidates: {len(elections)}", flush=True)
            all_candidates.extend(elections)

        if release_count < TARGET_RELEASES:
            releases = parse_releases(wikitext, iso_date)
            print(f"  Release candidates: {len(releases)}", flush=True)
            all_candidates.extend(releases)

        for candidate in all_candidates:
            article = candidate["article"]
            category = candidate["category"]

            # Skip duplicates
            if article in seen_articles:
                continue

            # Skip if we have enough of this category
            if category == "death" and death_count >= TARGET_DEATHS:
                continue
            if category == "sports" and sports_count >= TARGET_SPORTS:
                continue
            if category == "election" and election_count >= TARGET_ELECTIONS:
                continue
            if category == "release" and release_count >= TARGET_RELEASES:
                continue

            seen_articles.add(article)

            print(f"  [Fetching lead: {article}]", flush=True)
            lead = fetch_article_lead(article)
            time.sleep(SLEEP_SEC)

            if not lead or len(lead) < 50:
                print(f"    -> No lead or too short, skipping", flush=True)
                continue

            qid = f"post2026_{qid_counter:03d}"

            qa = None
            if category == "death":
                qa = make_death_qa(candidate, lead, qid)
            elif category == "sports":
                qa = make_sports_qa(candidate, lead, qid)
            elif category == "election":
                qa = make_election_qa(candidate, lead, qid)
            elif category == "release":
                qa = make_release_qa(candidate, lead, qid)

            if qa:
                qa_pairs.append(qa)
                qid_counter += 1
                if category == "death":
                    death_count += 1
                elif category == "sports":
                    sports_count += 1
                elif category == "election":
                    election_count += 1
                elif category == "release":
                    release_count += 1
                print(f"    -> QA generated: [{qid}] {qa['question'][:70]}", flush=True)
            else:
                print(f"    -> Could not generate QA for {article}", flush=True)

        # Early exit if we have enough
        total = death_count + sports_count + election_count + release_count
        if total >= 24:
            print(f"\n[Reached target of 24 QA pairs, stopping early]", flush=True)
            break

    # ── Output ────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("=== QA PAIRS OUTPUT ===")
    print("="*70)
    for qa in qa_pairs:
        print(json.dumps(qa))

    print("\n" + "="*70)
    print("=== SUMMARY ===")
    print(f"Total QA pairs: {len(qa_pairs)}")
    print(f"  Deaths:    {death_count}")
    print(f"  Sports:    {sports_count}")
    print(f"  Elections: {election_count}")
    print(f"  Releases:  {release_count}")
    print("="*70)

if __name__ == "__main__":
    main()
