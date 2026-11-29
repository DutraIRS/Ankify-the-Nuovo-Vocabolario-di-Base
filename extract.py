"""
Stage 1 & 2A: Parse Tullio De Mauro's 'Nuovo vocabolario di base della lingua italiana'
from PDF and concurrently retrieve Wiktionary English glosses and Italian Wikipedia
example sentences.

Dependencies:
    pip install pymupdf pandas requests tqdm
"""

from __future__ import annotations

import html
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PDF_PATH = Path("De Mauro Base 2026.pdf")
BASE_CSV_PATH = Path("demauro_vdb_base.csv")
RAW_CSV_PATH = Path("demauro_vdb_raw.csv")
RAW_CACHE_PATH = Path("wiki_raw_cache.jsonl")
ENRICHED_CACHE_PATH = Path("wiki_enrichment_cache.jsonl")

MAX_WORKERS = 12
USER_AGENT = "DeMauroLexiconBuilder/2.0 (https://example.org/lexicon; research@example.org)"

# ---------------------------------------------------------------------------
# Grammatical Abbreviation Expansion Tables (Italian & English)
# ---------------------------------------------------------------------------

POS_EXPANSIONS: list[tuple[str, str, str]] = [
    (r"\bv\.pronom\.intr\.\s*e\s*tr\.", "verbo pronominale intransitivo e transitivo", "intransitive and transitive pronominal verb"),
    (r"\bv\.pronom\.intr\.", "verbo pronominale intransitivo", "intransitive pronominal verb"),
    (r"\bv\.tr\.\s*e\s*intr\.", "verbo transitivo e intransitivo", "transitive and intransitive verb"),
    (r"\bv\.intr\.\s*e\s*tr\.", "verbo intransitivo e transitivo", "intransitive and transitive verb"),
    (r"\bv\.tr\.", "verbo transitivo", "transitive verb"),
    (r"\bv\.intr\.", "verbo intransitivo", "intransitive verb"),
    (r"\bp\.pres\.", "participio presente", "present participle"),
    (r"\bp\.pass\.", "participio passato", "past participle"),
    (r"\bs\.m\.\s*e\s*f\.inv\.", "sostantivo maschile e femminile invariabile", "invariable masculine and feminine noun"),
    (r"\bs\.f\.\s*e\s*m\.inv\.", "sostantivo femminile e maschile invariabile", "invariable feminine and masculine noun"),
    (r"\bs\.m\.\s*e\s*f\.", "sostantivo maschile e femminile", "masculine and feminine noun"),
    (r"\bs\.f\.\s*e\s*m\.", "sostantivo femminile e maschile", "feminine and masculine noun"),
    (r"\bs\.m\.inv\.", "sostantivo maschile invariabile", "invariable masculine noun"),
    (r"\bs\.f\.inv\.", "sostantivo femminile invariabile", "invariable feminine noun"),
    (r"\bs\.m\.pl\.", "sostantivo maschile plurale", "plural masculine noun"),
    (r"\bs\.f\.pl\.", "sostantivo femminile plurale", "plural feminine noun"),
    (r"\bs\.m\.sing\.", "sostantivo maschile singolare", "singular masculine noun"),
    (r"\bs\.f\.sing\.", "sostantivo femminile singolare", "singular feminine noun"),
    (r"\bs\.m\.", "sostantivo maschile", "masculine noun"),
    (r"\bs\.f\.", "sostantivo femminile", "feminine noun"),
    (r"\bagg\.num\.card\.inv\.", "aggettivo numerale cardinale invariabile", "invariable cardinal numeral adjective"),
    (r"\bagg\.num\.card\.", "aggettivo numerale cardinale", "cardinal numeral adjective"),
    (r"\bagg\.num\.ord\.", "aggettivo numerale ordinale", "ordinal numeral adjective"),
    (r"\bagg\.num\.pl\.", "aggettivo numerale plurale", "plural numeral adjective"),
    (r"\bagg\.compar\.inv\.", "aggettivo comparativo invariabile", "invariable comparative adjective"),
    (r"\bagg\.poss\.inv\.", "aggettivo possessivo invariabile", "invariable possessive adjective"),
    (r"\bagg\.poss\.", "aggettivo possessivo", "possessive adjective"),
    (r"\bagg\.indef\.inv\.", "aggettivo indefinito invariabile", "invariable indefinite adjective"),
    (r"\bagg\.indef\.", "aggettivo indefinito", "indefinite adjective"),
    (r"\bagg\.dimostr\.", "aggettivo dimostrativo", "demonstrative adjective"),
    (r"\bagg\.interr\.", "aggettivo interrogativo", "interrogative adjective"),
    (r"\bagg\.escl\.", "aggettivo esclamativo", "exclamative adjective"),
    (r"\bagg\.rel\.", "aggettivo relativo", "relative adjective"),
    (r"\bagg\.inv\.", "aggettivo invariabile", "invariable adjective"),
    (r"\bagg\.f\.", "aggettivo femminile", "feminine adjective"),
    (r"\bagg\.m\.", "aggettivo maschile", "masculine adjective"),
    (r"\bagg\.", "aggettivo", "adjective"),
    (r"\bpron\.pers\.", "pronome personale", "personal pronoun"),
    (r"\bpron\.dimostr\.m\.sing\.", "pronome dimostrativo maschile singolare", "masculine singular demonstrative pronoun"),
    (r"\bpron\.dimostr\.m\.\s*e\s*f\.pl\.", "pronome dimostrativo maschile e femminile plurale", "masculine and feminine plural demonstrative pronoun"),
    (r"\bpron\.dimostr\.m\.", "pronome dimostrativo maschile", "masculine demonstrative pronoun"),
    (r"\bpron\.dimostr\.inv\.", "pronome dimostrativo invariabile", "invariable demonstrative pronoun"),
    (r"\bpron\.dimostr\.", "pronome dimostrativo", "demonstrative pronoun"),
    (r"\bpron\.indef\.inv\.", "pronome indefinito invariabile", "invariable indefinite pronoun"),
    (r"\bpron\.indef\.m\.", "pronome indefinito maschile", "masculine indefinite pronoun"),
    (r"\bpron\.indef\.", "pronome indefinito", "indefinite pronoun"),
    (r"\bpron\.rel\.indef\.", "pronome relativo indefinito", "indefinite relative pronoun"),
    (r"\bpron\.rel\.", "pronome relativo", "relative pronoun"),
    (r"\bpron\.interr\.", "pronome interrogativo", "interrogative pronoun"),
    (r"\bpron\.escl\.", "pronome esclamativo", "exclamative pronoun"),
    (r"\bpron\.poss\.", "pronome possessivo", "possessive pronoun"),
    (r"\bpron\.num\.pl\.", "pronome numerale plurale", "plural numeral pronoun"),
    (r"\bart\.det\.m\.sing\.", "articolo determinativo maschile singolare", "masculine singular definite article"),
    (r"\bart\.det\.f\.sing\.", "articolo determinativo femminile singolare", "feminine singular definite article"),
    (r"\bart\.det\.m\.pl\.", "articolo determinativo maschile plurale", "masculine plural definite article"),
    (r"\bart\.det\.f\.pl\.", "articolo determinativo femminile plurale", "feminine plural definite article"),
    (r"\bart\.indet\.m\.sing\.", "articolo indeterminativo maschile singolare", "masculine singular indefinite article"),
    (r"\bart\.indet\.f\.sing\.", "articolo indeterminativo femminile singolare", "feminine singular indefinite article"),
    (r"\bdi prima pers\.sing\.", "di prima persona singolare", "first-person singular"),
    (r"\bdi prima pers\.pl\.", "di prima persona plurale", "first-person plural"),
    (r"\bdi seconda pers\.sing\.", "di seconda persona singolare", "second-person singular"),
    (r"\bdi seconda pers\.pl\.", "di seconda persona plurale", "second-person plural"),
    (r"\bdi terza pers\.m\.sing\.", "di terza persona maschile singolare", "third-person masculine singular"),
    (r"\bdi terza pers\.f\.sing\.", "di terza persona femminile singolare", "third-person feminine singular"),
    (r"\bdi terza pers\.m\.pl\.", "di terza persona maschile plurale", "third-person masculine plural"),
    (r"\bdi terza pers\.f\.pl\.", "di terza persona femminile plurale", "third-person feminine plural"),
    (r"\bdi terza pers\.m\.\s*e\s*f\.pl\.", "di terza persona maschile e femminile plurale", "third-person masculine and feminine plural"),
    (r"\bdi terza pers\.m\.\s*e\s*f\.sing\.\s*e\s*pl\.", "di terza persona maschile e femminile singolare e plurale", "third-person masculine and feminine singular and plural"),
    (r"\bdi terza pers\.sing\.", "di terza persona singolare", "third-person singular"),
    (r"\bdi terza pers\.pl\.", "di terza persona plurale", "third-person plural"),
    (r"\bloc\.\s*di\s*comando", "locuzione di comando", "command phrase"),
    (r"\bavv\.", "avverbio", "adverb"),
    (r"\bprep\.", "preposizione", "preposition"),
    (r"\bcong\.", "congiunzione", "conjunction"),
    (r"\binter\.", "interiezione", "interjection"),
    (r"\bsigla\b", "sigla", "acronym / initialism"),
    (r"\bsimb\.", "simbolo", "symbol"),
    (r"\blat\.", "voce latina", "Latinism"),
]

GRAMMAR_TOKEN_RE = re.compile(
    r"^(?:"
    r"s\.(?:m|f)\.(?:\s*e\s*(?:m|f)\.)?(?:\s*(?:inv\.|pl\.|sing\.))?|"
    r"v\.(?:tr|intr|pronom)\.(?:\s*e\s*(?:tr|intr)\.)?(?:\s*(?:intr\.|tr\.))?|"
    r"agg\.(?:\s*(?:inv\.|indef\.|dimostr\.|num\.(?:card|ord|pl)\.(?:\s*inv\.)?|poss\.|interr\.|escl\.|rel\.|compar\.inv\.|f\.|m\.))*|"
    r"avv\.|prep\.|cong\.|inter\.|sigla|simb\.|lat\.|"
    r"pron\.(?:pers\.|dimostr\.|indef\.|rel\.|interr\.|escl\.|poss\.|num\.)?(?:\s*(?:m\.|f\.|inv\.|pl\.|sing\.|e\s*f\.))*|"
    r"art\.(?:det|indet)\.(?:m|f)\.(?:sing|pl)\.|"
    r"p\.(?:pres|pass)\.|"
    r"loc\.\s*di\s*comando|"
    r"di\s+(?:prima|seconda|terza)\s+pers\.(?:\s*(?:m\.|f\.|sing\.|pl\.|inv\.|e\s*f\.|e\s*pl\.))*|"
    r"e\s+(?:m\.inv\.|f\.inv\.|f\.|m\.|tr\.|intr\.|pl\.|sing\.)"
    r")$",
    re.IGNORECASE,
)

ITALIAN_ABBREV_RE = re.compile(
    r"\b(?:es|ecc|dott|prof|ing|avv|sig|sigg|n|nn|sec|secc|art|artt|cap|vol|pag|pp|cfr|vs|s\.m|s\.f|S|St)\.$",
    re.IGNORECASE,
)


def expand_pos_tags(pos_str: str) -> tuple[str, str]:
    if not pos_str or not pos_str.strip():
        return "", ""

    expanded_it = pos_str
    expanded_en = pos_str

    for pattern, it_full, en_full in POS_EXPANSIONS:
        expanded_it = re.sub(pattern, it_full, expanded_it, flags=re.IGNORECASE)
        expanded_en = re.sub(pattern, en_full, expanded_en, flags=re.IGNORECASE)

    expanded_en = re.sub(r"(?<=\w)\s+e\s+(?=\w)", " and ", expanded_en)
    return expanded_it.strip(), expanded_en.strip()


# ---------------------------------------------------------------------------
# 1. PDF Extraction
# ---------------------------------------------------------------------------


def _classify_span_tier(flags: int, font_name: str) -> str:
    fname = font_name.lower()
    is_bold = bool(flags & 16) or ("bold" in fname) or ("black" in fname) or ("neretto" in fname)
    is_italic = bool(flags & 2) or ("italic" in fname) or ("oblique" in fname) or ("corsivo" in fname)

    if is_bold:
        return "fondamentale"
    if is_italic:
        return "alta_disponibilita"
    return "alto_uso"


def _normalize_pos_spacing(text: str) -> str:
    text = re.sub(r"\bv\.\s+(tr|intr|pronom)\.", r"v.\1.", text)
    text = re.sub(r"\bv\.pronom\.\s+(intr|tr)\.", r"v.pronom.\1.", text)
    text = re.sub(r"\bagg\.\s+(inv|indef|dimostr|num|poss|interr|escl|rel|compar|f|m)\.", r"agg.\1.", text)
    text = re.sub(r"\bpron\.\s+(pers|dimostr|indef|rel|interr|escl|poss|num)\.", r"pron.\1.", text)
    text = re.sub(r"\bp\.\s+(pres|pass)\.", r"p.\1.", text)
    text = re.sub(r"\bs\.(m|f)\.\s+(inv|pl|sing)\.", r"s.\1.\2.", text)
    text = re.sub(r"\bs\.(m|f)\.\s+e\s+(m|f)\.\s+(inv|pl|sing)\.", r"s.\1. e \2.\3.", text)
    text = re.sub(r"\bcard\.\s+inv\.", r"card.inv.", text)
    return text


def extract_demauro_dataframe(pdf_path: Path) -> pd.DataFrame:
    doc = pymupdf.open(pdf_path)
    chars: list[tuple[str, str, int]] = []

    for page_idx, page in enumerate(doc, start=1):
        page_height = page.rect.height
        top_min = 285.0 if page_idx == 1 else 28.0
        bot_max = page_height - 25.0

        blocks = sorted(
            page.get_text("dict")["blocks"],
            key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)),
        )

        for block in blocks:
            if block.get("type") != 0:
                continue

            lines = sorted(
                block.get("lines", []),
                key=lambda ln: (round(ln["bbox"][1], 1), round(ln["bbox"][0], 1)),
            )

            for line in lines:
                y0, y1 = line["bbox"][1], line["bbox"][3]
                if y0 < top_min or y1 > bot_max:
                    continue

                line_text = "".join(s["text"] for s in line["spans"]).strip()
                if not line_text:
                    continue

                if any(
                    marker in line_text
                    for marker in (
                        "Il neretto tondo indica",
                        "Internazionale |",
                        "Il Nuovo vocabolario di base",
                        "A cura di Tullio De Mauro",
                        "23 dicembre 2016",
                    )
                ):
                    continue

                if re.fullmatch(r"[A-Z]", line_text):
                    chars.append((",", "alto_uso", page_idx))
                    continue

                for span in line["spans"]:
                    txt = span["text"]
                    if not txt:
                        continue
                    tier = _classify_span_tier(span["flags"], span["font"])
                    for ch in txt:
                        if ch != "\n":
                            chars.append((ch, tier, page_idx))

                if chars and chars[-1][0] == "-":
                    chars.pop()
                else:
                    chars.append((" ", chars[-1][1] if chars else "alto_uso", page_idx))

    full_text = "".join(c[0] for c in chars)

    segments: list[tuple[str, str, int]] = []
    start = 0
    for match in re.finditer(r",", full_text):
        end = match.start()
        seg_text = full_text[start:end].strip()
        if seg_text:
            first_idx = start
            while first_idx < end and full_text[first_idx].isspace():
                first_idx += 1
            seg_tier = chars[first_idx][1] if first_idx < len(chars) else "alto_uso"
            seg_page = chars[first_idx][2] if first_idx < len(chars) else 1
            segments.append((seg_text, seg_tier, seg_page))
        start = match.end()

    tail_text = full_text[start:].strip()
    if tail_text:
        first_idx = start
        while first_idx < len(full_text) and full_text[first_idx].isspace():
            first_idx += 1
        if first_idx < len(chars):
            segments.append((tail_text, chars[first_idx][1], chars[first_idx][2]))

    entries: list[dict[str, Any]] = []
    current_entry: dict[str, Any] | None = None

    for seg, tier, page_num in segments:
        seg_clean = _normalize_pos_spacing(re.sub(r"\s+", " ", seg).strip())
        if not seg_clean:
            continue

        if current_entry is not None and GRAMMAR_TOKEN_RE.match(seg_clean):
            current_entry["pos_parts"].append(seg_clean)
            continue

        if current_entry is not None:
            entries.append(current_entry)

        tokens = seg_clean.split(" ")
        headword_tokens = [tokens[0]]
        pos_tokens: list[str] = []

        for idx in range(1, len(tokens)):
            remainder = " ".join(tokens[idx:])
            if GRAMMAR_TOKEN_RE.match(tokens[idx]) or GRAMMAR_TOKEN_RE.match(remainder):
                pos_tokens = tokens[idx:]
                break
            headword_tokens.append(tokens[idx])

        raw_hw = " ".join(headword_tokens).strip()
        homo_match = re.match(r"^([¹²³⁴1-4'])\s*(.+)$", raw_hw)
        if homo_match:
            homo_marker = homo_match.group(1)
            clean_hw = homo_match.group(2).strip()
        else:
            homo_marker = None
            clean_hw = raw_hw

        current_entry = {
            "word": clean_hw,
            "raw_headword": raw_hw,
            "homograph_index": homo_marker,
            "pos_parts": [" ".join(pos_tokens)] if pos_tokens else [],
            "tier": tier,
            "page": page_num,
        }

    if current_entry is not None:
        entries.append(current_entry)

    rows = []
    for i, e in enumerate(entries, start=1):
        pos_compact = ", ".join(p for p in e["pos_parts"] if p)
        pos_it, pos_en = expand_pos_tags(pos_compact)
        rows.append(
            {
                "id": i,
                "word": e["word"],
                "raw_headword": e["raw_headword"],
                "homograph_index": e["homograph_index"],
                "pos": pos_compact,
                "pos_expanded_it": pos_it,
                "pos_expanded_en": pos_en,
                "tier": e["tier"],
                "page": e["page"],
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Multithreaded Wikimedia Retrieval (Glosses + Italian Wikipedia Sentences)
# ---------------------------------------------------------------------------

_thread_local = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        retry = Retry(
            total=4,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=24, pool_maxsize=24)
        session.mount("https://", adapter)
        _thread_local.session = session
    return _thread_local.session


def _clean_wiktionary_html(raw_html: str) -> str:
    text = re.sub(r"<style[^>]*>.*?</style>", "", raw_html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def get_wiktionary_english_translation(word: str) -> str:
    session = _get_session()
    url = f"https://en.wiktionary.org/api/rest_v1/page/definition/{requests.utils.quote(word)}"
    try:
        resp = session.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            it_entries = data.get("it", [])
            glosses: list[str] = []
            for entry in it_entries:
                for defn in entry.get("definitions", []):
                    clean_def = _clean_wiktionary_html(defn.get("definition", ""))
                    if clean_def and clean_def not in glosses:
                        glosses.append(clean_def)
                    if len(glosses) >= 3:
                        break
                if len(glosses) >= 3:
                    break
            if glosses:
                return " | ".join(glosses)
    except requests.RequestException:
        pass

    wiki_api = "https://it.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "langlinks",
        "lllang": "en",
        "titles": word,
        "redirects": 1,
        "format": "json",
    }
    try:
        resp = session.get(wiki_api, params=params, timeout=10)
        if resp.status_code == 200:
            pages = resp.json().get("query", {}).get("pages", {})
            for page_data in pages.values():
                langlinks = page_data.get("langlinks", [])
                if langlinks:
                    return langlinks[0].get("*", "")
    except requests.RequestException:
        pass

    return ""


def _split_italian_sentences(text: str) -> list[str]:
    text = re.sub(r"==+[^=]+==+", " ", text)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀÈÉÌÒÙ\"«])", text)
    sentences: list[str] = []
    buffer = ""

    for part in raw_parts:
        candidate = f"{buffer} {part}".strip() if buffer else part.strip()
        last_word = candidate.split()[-1] if candidate.split() else ""
        if ITALIAN_ABBREV_RE.search(last_word):
            buffer = candidate
            continue
        sentences.append(candidate)
        buffer = ""

    if buffer:
        sentences.append(buffer)
    return sentences


def get_wikipedia_italian_sentences(word: str, max_sentences: int = 3) -> list[str]:
    session = _get_session()
    wiki_api = "https://it.wikipedia.org/w/api.php"
    search_params = {
        "action": "query",
        "list": "search",
        "srsearch": f'"{word}"',
        "srlimit": 10,
        "format": "json",
    }
    try:
        search_resp = session.get(wiki_api, params=search_params, timeout=10)
        search_resp.raise_for_status()
        hits = search_resp.json().get("query", {}).get("search", [])
    except requests.RequestException:
        return []

    if not hits:
        return []

    page_ids = "|".join(str(h["pageid"]) for h in hits)
    extract_params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "exintro": 0,
        "pageids": page_ids,
        "format": "json",
    }
    try:
        ext_resp = session.get(wiki_api, params=extract_params, timeout=10)
        ext_resp.raise_for_status()
        pages = ext_resp.json().get("query", {}).get("pages", {})
    except requests.RequestException:
        return []

    word_re = re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)
    collected: list[str] = []

    for page_data in pages.values():
        extract = page_data.get("extract", "")
        for sent in _split_italian_sentences(extract):
            if sent.endswith("...") or sent.endswith("…"):
                continue
            if 40 <= len(sent) <= 240 and word_re.search(sent):
                if sent not in collected:
                    collected.append(sent)
                if len(collected) >= max_sentences:
                    return collected

    return collected


def _fetch_raw_word(word: str) -> dict[str, Any]:
    en_translation = get_wiktionary_english_translation(word)
    it_sentences = (get_wikipedia_italian_sentences(word, max_sentences=3) + ["", "", ""])[:3]
    return {
        "word": word,
        "english_translation": en_translation,
        "wiki_sentence_1_it": it_sentences[0],
        "wiki_sentence_2_it": it_sentences[1],
        "wiki_sentence_3_it": it_sentences[2],
    }


def load_jsonl_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                cache[record["word"]] = record
    return cache


def fetch_wikimedia_data(
    df_base: pd.DataFrame,
    limit: int | None = None,
    tier_filter: str | None = None,
    max_workers: int = MAX_WORKERS,
) -> pd.DataFrame:
    target_df = df_base.copy()
    if tier_filter:
        target_df = target_df[target_df["tier"] == tier_filter].copy()
    if limit is not None:
        target_df = target_df.head(limit).copy()

    unique_words = target_df["word"].dropna().unique().tolist()
    raw_cache = load_jsonl_cache(RAW_CACHE_PATH)

    # Reuse any words already fetched in an earlier enrichment cache
    for w, rec in load_jsonl_cache(ENRICHED_CACHE_PATH).items():
        if w not in raw_cache:
            raw_cache[w] = {
                "word": w,
                "english_translation": rec.get("english_translation", ""),
                "wiki_sentence_1_it": rec.get("wiki_sentence_1_it", ""),
                "wiki_sentence_2_it": rec.get("wiki_sentence_2_it", ""),
                "wiki_sentence_3_it": rec.get("wiki_sentence_3_it", ""),
            }

    pending_words = [w for w in unique_words if w not in raw_cache]
    write_lock = threading.Lock()

    if pending_words:
        with RAW_CACHE_PATH.open("a", encoding="utf-8") as raw_file:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(_fetch_raw_word, w): w for w in pending_words}
                for future in tqdm(as_completed(futures), total=len(futures), desc="Fetching Wikimedia data"):
                    word = futures[future]
                    try:
                        rec = future.result()
                    except Exception as exc:
                        print(f"[ERROR] '{word}' failed: {exc}")
                        continue
                    with write_lock:
                        raw_cache[word] = rec
                        raw_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        raw_file.flush()

    raw_df = pd.DataFrame(list(raw_cache.values()))
    if raw_df.empty:
        return target_df
    return target_df.merge(raw_df, on="word", how="left")


if __name__ == "__main__":
    df_base = extract_demauro_dataframe(PDF_PATH)
    df_base.to_csv(BASE_CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"Extracted {len(df_base)} lexical entries -> {BASE_CSV_PATH}")
    print(df_base["tier"].value_counts())

    df_raw = fetch_wikimedia_data(df_base, limit=None, tier_filter=None, max_workers=MAX_WORKERS)
    df_raw.to_csv(RAW_CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved raw dataset ({len(df_raw)} rows) -> {RAW_CSV_PATH}")
