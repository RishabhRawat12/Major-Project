"""Fetch and clean selected official documentation sections and local PDFs/TXTs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pymupdf
import requests
from bs4 import BeautifulSoup

from src.config import PATHS, ensure_directories
from src.docs_catalog import DocSource, OFFICIAL_DOC_SOURCES

REQUEST_HEADERS = {
    "User-Agent": "AdaptiveRAG-AcademicProject/1.0 (Educational CS Knowledge Assistant)"
}

# Selectors targeting main content containers on each official documentation site
SITE_CONTENT_SELECTORS = {
    "docs.python.org": ["div.body", "section", "main"],
    "www.postgresql.org": ["div#docContent", "main"],
    "git-scm.com": ["div#main", "div.man-page", "main"],
    "fastapi.tiangolo.com": ["article.md-content__inner", "main", "article"],
    "docs.docker.com": ["article", "main"],
    "redis.io": ["main", "article"],
}

NOISE_TAGS = ["nav", "header", "footer", "aside", "script", "style", "noscript", "svg", "button"]


def clean_extracted_text(text: str) -> str:
    """Normalize extracted text by fixing hyphenation, collapsing blank lines, and removing boilerplate."""
    # Fix soft line-break hyphenation common in PDFs
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Remove Sphinx pilcrow anchors (¶) and Git/Markdown copy-link artifacts
    text = text.replace("¶", "")
    # Collapse leading/trailing spaces on lines to avoid multi-KB HTML indentation bloat
    lines = [line.strip() for line in text.splitlines()]
    # Drop isolated navigation/UI crumbs and PDF page-number headers/footers (e.g. "11 | P a g e")
    page_marker_re = re.compile(r"^(\d+\s*\|\s*p\s*a\s*g\s*e|page\s+\d+(\s+of\s+\d+)?|\d+)$", re.IGNORECASE)
    drop_exact = {
        "Table of Contents",
        "Navigation",
        "Previous",
        "Prev",
        "Up",
        "Home",
        "Next",
        "Copy",
        "Feedback",
        "Edit this page",
        "On this page",
    }
    filtered = [
        line for line in lines
        if line.strip() not in drop_exact and not page_marker_re.match(line.strip())
    ]
    cleaned = "\n".join(filtered)
    # Collapse 3+ consecutive newlines into 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_html_main_text(html: str, url: str) -> str:
    """Extract and clean the main documentation body from an HTML page."""
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in NOISE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Remove table-of-contents sidebars / breadcrumbs commonly styled by class
    for noise_sel in [".sphinxsidebar", ".related", ".md-sidebar", ".breadcrumbs", ".nav-sidebar", ".toc"]:
        for elem in soup.select(noise_sel):
            elem.decompose()

    container = None
    for domain, selectors in SITE_CONTENT_SELECTORS.items():
        if domain in url:
            for sel in selectors:
                container = soup.select_one(sel)
                if container is not None:
                    break
            break

    target = container if container is not None else (soup.body or soup)
    raw_text = target.get_text(separator="\n")
    return clean_extracted_text(raw_text)


def fetch_official_docs(
    sources: Iterable[DocSource] = OFFICIAL_DOC_SOURCES,
    overwrite: bool = False,
    timeout: int = 20,
) -> list[dict]:
    """Download and clean the curated official documentation pages into data/clean_docs/."""
    ensure_directories()
    manifest: list[dict] = []

    for src in sources:
        out_txt = PATHS.clean_docs_dir / f"{src.doc_id}.txt"
        out_meta = PATHS.clean_docs_dir / f"{src.doc_id}.meta.json"

        if out_txt.exists() and out_meta.exists() and not overwrite:
            meta = json.loads(out_meta.read_text(encoding="utf-8"))
            manifest.append(meta)
            continue

        try:
            resp = requests.get(src.url, headers=REQUEST_HEADERS, timeout=timeout)
            resp.raise_for_status()
            if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
                resp.encoding = "utf-8"
            cleaned = extract_html_main_text(resp.text, src.url)
            if getattr(src, "max_chars", 0) and len(cleaned) > src.max_chars:
                cleaned = cleaned[: src.max_chars].rsplit("\n", 1)[0].strip()

            if len(cleaned) < 200:
                manifest.append({
                    "doc_id": src.doc_id,
                    "source_document": src.source_document,
                    "source_section": src.source_section,
                    "source_url": src.url,
                    "status": "too_short",
                    "chars": len(cleaned),
                })
                continue

            out_txt.write_text(cleaned, encoding="utf-8")
            meta = {
                "doc_id": src.doc_id,
                "source_document": src.source_document,
                "source_section": src.source_section,
                "source_url": src.url,
                "file_path": str(out_txt),
                "status": "ok",
                "chars": len(cleaned),
            }
            out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            manifest.append(meta)
        except Exception as exc:
            manifest.append({
                "doc_id": src.doc_id,
                "source_document": src.source_document,
                "source_section": src.source_section,
                "source_url": src.url,
                "status": f"error: {exc}",
                "chars": 0,
            })

    manifest_path = PATHS.clean_docs_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def extract_pdf_pages(pdf_path: Path) -> list[dict]:
    """Extract cleaned text per page from a PDF using PyMuPDF."""
    pages: list[dict] = []
    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            text = clean_extracted_text(page.get_text("text"))
            if text:
                pages.append({
                    "page_number": page_idx,
                    "text": text,
                })
    return pages
