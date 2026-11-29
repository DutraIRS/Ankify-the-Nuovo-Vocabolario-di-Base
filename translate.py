"""
Stage 2B: Batch-translate Italian Wikipedia sentences from demauro_vdb_raw.csv
into English on CUDA (optimized for 4 GB GPUs such as GTX 1650) using PyTorch
MarianMT (Helsinki-NLP/opus-mt-it-en) or Argos Translate, with incremental JSONL
checkpointing and automatic CPU / online fallbacks.

Usage:
    python translate.py
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration (tuned for 4 GB VRAM GPUs)
# ---------------------------------------------------------------------------

RAW_CSV_PATH = Path("demauro_vdb_raw.csv")
RAW_CACHE_PATH = Path("wiki_raw_cache.jsonl")
ENRICHED_CACHE_PATH = Path("wiki_enrichment_cache.jsonl")
ENRICHED_CSV_PATH = Path("demauro_vdb_enriched.csv")

PYTORCH_BATCH_SIZE = 16
NUM_BEAMS = 2
MAX_SOURCE_TOKENS = 96
MAX_NEW_TOKENS = 96
FLUSH_EVERY_N_BATCHES = 10

ONLINE_BATCH_MAX_CHARS = 4500
ONLINE_MIN_INTERVAL = 2.0


def load_jsonl_cache(path: Path, require_translations: bool = False) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if require_translations:
                missing_en = any(
                    record.get(f"wiki_sentence_{i}_it") and not record.get(f"wiki_sentence_{i}_en")
                    for i in (1, 2, 3)
                )
                if missing_en:
                    continue
            cache[record["word"]] = record
    return cache


def _configure_windows_cuda_dlls() -> bool:
    """Expose PyTorch's bundled CUDA DLLs (cublas/cudart) to CTranslate2 on Windows."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        torch_lib = Path(torch.__file__).parent / "lib"
        if torch_lib.exists() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
        return True
    except Exception:
        return False


def _build_local_translator():
    """Initialize CUDA-accelerated local neural translation (PyTorch MarianMT -> Argos CUDA)."""
    # 1. PyTorch + Hugging Face MarianMT (FP16 length-sorted batched GPU inference)
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        model_name = "Helsinki-NLP/opus-mt-it-en"
        has_cuda = torch.cuda.is_available()
        device = "cuda" if has_cuda else "cpu"
        gpu_label = torch.cuda.get_device_name(0) if has_cuda else "CPU"
        print(f"Loading {model_name} on {device} ({gpu_label})...")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        if has_cuda:
            model = model.half()
        model.to(device)
        model.eval()

        def translate_hf_batched(sentences: list[str], on_batch_done=None) -> dict[str, str]:
            # Sort by length so uniform-length batches avoid unnecessary padding
            sorted_sents = sorted(sentences, key=len)
            mapping: dict[str, str] = {}

            batch_starts = range(0, len(sorted_sents), PYTORCH_BATCH_SIZE)
            for batch_idx, start in enumerate(
                tqdm(batch_starts, desc=f"Translating (MarianMT {device.upper()})"),
                start=1,
            ):
                batch = sorted_sents[start : start + PYTORCH_BATCH_SIZE]
                encoded = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=MAX_SOURCE_TOKENS,
                ).to(device)
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded,
                        num_beams=NUM_BEAMS,
                        max_new_tokens=MAX_NEW_TOKENS,
                        early_stopping=True,
                    )
                decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                for src, tgt in zip(batch, decoded):
                    mapping[src] = tgt.strip()

                del encoded, generated
                if on_batch_done is not None and batch_idx % FLUSH_EVERY_N_BATCHES == 0:
                    on_batch_done(mapping)

            if on_batch_done is not None:
                on_batch_done(mapping)
            return mapping

        return translate_hf_batched
    except Exception as exc:
        print(f"[INFO] Hugging Face MarianMT unavailable ({exc}); initializing Argos Translate...")

    # 2. Argos Translate (CTranslate2 on CUDA via PyTorch's CUDA libraries)
    try:
        has_cuda = _configure_windows_cuda_dlls()
        os.environ["ARGOS_DEVICE_TYPE"] = "cuda" if has_cuda else "cpu"
        os.environ.setdefault("ARGOS_CHUNK_TYPE", "SPACY")

        import argostranslate.package
        import argostranslate.settings
        import argostranslate.translate

        argostranslate.settings.device_type = "cuda" if has_cuda else "cpu"

        installed = argostranslate.translate.get_installed_languages()
        it_lang = next((lang for lang in installed if lang.code == "it"), None)
        en_lang = next((lang for lang in installed if lang.code == "en"), None)

        if it_lang is None or en_lang is None:
            print("Downloading Argos Translate it->en model (~100 MB)...")
            argostranslate.package.update_package_index()
            available = argostranslate.package.get_available_packages()
            pkg = next(p for p in available if p.from_code == "it" and p.to_code == "en")
            argostranslate.package.install_from_path(pkg.download())
            installed = argostranslate.translate.get_installed_languages()
            it_lang = next(lang for lang in installed if lang.code == "it")
            en_lang = next(lang for lang in installed if lang.code == "en")

        translator = it_lang.get_translation(en_lang)
        active_device = argostranslate.settings.device_type

        def translate_argos_batched(sentences: list[str], on_batch_done=None) -> dict[str, str]:
            nonlocal translator, active_device
            if sentences and active_device == "cuda":
                try:
                    _ = translator.translate(sentences[0])
                except Exception as cuda_exc:
                    print(f"[WARN] Argos CUDA initialization failed ({cuda_exc}); falling back to CPU...")
                    os.environ["ARGOS_DEVICE_TYPE"] = "cpu"
                    argostranslate.settings.device_type = "cpu"
                    active_device = "cpu"
                    installed_cpu = argostranslate.translate.get_installed_languages()
                    it_cpu = next(lang for lang in installed_cpu if lang.code == "it")
                    en_cpu = next(lang for lang in installed_cpu if lang.code == "en")
                    translator = it_cpu.get_translation(en_cpu)

            mapping: dict[str, str] = {}
            desc = f"Translating (Argos {active_device.upper()})"
            for idx, s in enumerate(tqdm(sentences, desc=desc), start=1):
                mapping[s] = translator.translate(s).strip()
                if on_batch_done is not None and idx % 200 == 0:
                    on_batch_done(mapping)
            if on_batch_done is not None:
                on_batch_done(mapping)
            return mapping

        return translate_argos_batched
    except Exception as exc:
        print(f"[INFO] Argos Translate unavailable ({exc}); falling back to online chunked translation.")

    return None


def _translate_online_chunk(chunk: list[str]) -> list[str]:
    from deep_translator import GoogleTranslator

    cleaned = [re.sub(r"\s+", " ", s).strip() for s in chunk]
    payload = "\n".join(cleaned)

    for attempt in range(4):
        time.sleep(ONLINE_MIN_INTERVAL)
        try:
            res = GoogleTranslator(source="it", target="en").translate(payload)
            if not res:
                raise RuntimeError("Empty response from GoogleTranslator")
            lines = [ln.strip() for ln in res.split("\n") if ln.strip()]
            if len(lines) == len(cleaned):
                return lines
            if len(cleaned) > 1:
                mid = len(cleaned) // 2
                return _translate_online_chunk(cleaned[:mid]) + _translate_online_chunk(cleaned[mid:])
            return [res.strip()]
        except Exception as exc:
            wait_s = 30.0 * (attempt + 1)
            print(f"\n[WARN] Online translator throttled ({type(exc).__name__}); backing off {wait_s:.0f}s...")
            time.sleep(wait_s)

    raise RuntimeError("Online translation failed after repeated backoffs.")


def translate_dataset() -> pd.DataFrame:
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {RAW_CSV_PATH}. Run get_data.py first.")

    df_raw = pd.read_csv(RAW_CSV_PATH, keep_default_na=False)
    raw_cache = load_jsonl_cache(RAW_CACHE_PATH, require_translations=False)
    final_cache = load_jsonl_cache(ENRICHED_CACHE_PATH, require_translations=True)

    raw_cols = ["word", "english_translation", "wiki_sentence_1_it", "wiki_sentence_2_it", "wiki_sentence_3_it"]
    for row in df_raw[raw_cols].drop_duplicates("word").to_dict("records"):
        w = row["word"]
        if w and w not in raw_cache:
            raw_cache[w] = row

    unique_words = [w for w in df_raw["word"].unique().tolist() if w]
    pending_words = [w for w in unique_words if w in raw_cache and w not in final_cache]

    if pending_words:
        unique_sents: list[str] = []
        seen_sents: set[str] = set()
        for w in pending_words:
            rec = raw_cache[w]
            for i in (1, 2, 3):
                s = str(rec.get(f"wiki_sentence_{i}_it", "")).strip()
                if s and s not in seen_sents:
                    seen_sents.add(s)
                    unique_sents.append(s)

        print(f"Pending words: {len(pending_words)} | Unique sentences to translate: {len(unique_sents)}")
        local_translator = _build_local_translator()

        with ENRICHED_CACHE_PATH.open("a", encoding="utf-8") as out_file:
            unflushed_words = list(pending_words)

            def flush_completed_words(sent_to_en: dict[str, str]) -> None:
                nonlocal unflushed_words
                still_waiting: list[str] = []
                wrote_any = False
                for w in unflushed_words:
                    if w in final_cache:
                        continue
                    raw_rec = raw_cache[w]
                    req_sents = [
                        str(raw_rec.get(f"wiki_sentence_{i}_it", "")).strip()
                        for i in (1, 2, 3)
                        if str(raw_rec.get(f"wiki_sentence_{i}_it", "")).strip()
                    ]
                    if all(s in sent_to_en for s in req_sents):
                        full_rec = {
                            "word": w,
                            "english_translation": raw_rec.get("english_translation", ""),
                            "wiki_sentence_1_it": raw_rec.get("wiki_sentence_1_it", ""),
                            "wiki_sentence_1_en": sent_to_en.get(str(raw_rec.get("wiki_sentence_1_it", "")).strip(), ""),
                            "wiki_sentence_2_it": raw_rec.get("wiki_sentence_2_it", ""),
                            "wiki_sentence_2_en": sent_to_en.get(str(raw_rec.get("wiki_sentence_2_it", "")).strip(), ""),
                            "wiki_sentence_3_it": raw_rec.get("wiki_sentence_3_it", ""),
                            "wiki_sentence_3_en": sent_to_en.get(str(raw_rec.get("wiki_sentence_3_it", "")).strip(), ""),
                        }
                        final_cache[w] = full_rec
                        out_file.write(json.dumps(full_rec, ensure_ascii=False) + "\n")
                        wrote_any = True
                    else:
                        still_waiting.append(w)
                unflushed_words = still_waiting
                if wrote_any:
                    out_file.flush()

            if local_translator is not None and unique_sents:
                local_translator(unique_sents, on_batch_done=flush_completed_words)
            elif not unique_sents:
                flush_completed_words({})
            else:
                sent_to_en: dict[str, str] = {}
                chunks: list[list[str]] = []
                cur_chunk: list[str] = []
                cur_len = 0
                for s in unique_sents:
                    if cur_chunk and cur_len + len(s) + 1 > ONLINE_BATCH_MAX_CHARS:
                        chunks.append(cur_chunk)
                        cur_chunk = []
                        cur_len = 0
                    cur_chunk.append(s)
                    cur_len += len(s) + 1
                if cur_chunk:
                    chunks.append(cur_chunk)

                for chunk in tqdm(chunks, desc="Translating (4,500-char online batches)"):
                    en_chunk = _translate_online_chunk(chunk)
                    for it_s, en_s in zip(chunk, en_chunk):
                        sent_to_en[it_s] = en_s
                    flush_completed_words(sent_to_en)

    base_cols = [
        "id",
        "word",
        "raw_headword",
        "homograph_index",
        "pos",
        "pos_expanded_it",
        "pos_expanded_en",
        "tier",
        "page",
    ]
    enrichment_cols = [
        "word",
        "english_translation",
        "wiki_sentence_1_it",
        "wiki_sentence_1_en",
        "wiki_sentence_2_it",
        "wiki_sentence_2_en",
        "wiki_sentence_3_it",
        "wiki_sentence_3_en",
    ]

    enrichment_df = pd.DataFrame(list(final_cache.values()), columns=enrichment_cols)
    df_enriched = df_raw[base_cols].merge(enrichment_df, on="word", how="left")
    df_enriched.to_csv(ENRICHED_CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved enriched dataset ({len(df_enriched)} rows) -> {ENRICHED_CSV_PATH}")
    return df_enriched


if __name__ == "__main__":
    translate_dataset()