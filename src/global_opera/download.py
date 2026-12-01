"""OPERA DSWx granule search (NASA CMR) and download into the tile store.

Granules go into the tile store (``<root>/<product>/<tile>/<file>``), where each one
is stored once, and each reservoir gets an index of the granules it uses.

Search: one CMR ``granules.json`` query per reservoir, with the reservoir
polygon's bounding box padded by ``download.bbox_pad_deg`` degrees, the product's
date range, and only ``<layer>.tif`` data links. CMR search needs no login;
downloads use the Earthdata login in ``~/.netrc`` (machine urs.earthdata.nasa.gov) through curl.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

import pandas as pd

from .config import settings_from_cfg
from .tile_store import granule_path, tile_of, write_index

CONCEPT_ID = {
    "hls": "C2617126679-POCLOUD",  # OPERA_L3_DSWX-HLS_V1
    "s1": "C2949811996-POCLOUD",  # OPERA_L3_DSWX-S1_V1
}
CMR_GRANULES_JSON = "https://cmr.earthdata.nasa.gov/search/granules.json"
_TIF_RE = re.compile(r"\.tif(f)?($|\?)", re.IGNORECASE)


@dataclass
class DownloadSettings:
    hls_date_range: list[str] = field(default_factory=lambda: ["2023-01-01", "2025-12-31"])
    s1_date_range: list[str] = field(default_factory=lambda: ["2024-01-01", "2025-12-31"])
    bbox_pad_deg: float = 0.01
    layer: str = "B01_WTR"
    page_size: int = 2000
    n_workers: int = 12
    curl_retries: int = 5

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "DownloadSettings":
        return settings_from_cfg(cls, cfg, "download")

    def date_range(self, product: str) -> tuple[str, str]:
        start, end = self.hls_date_range if product == "hls" else self.s1_date_range
        return str(start), str(end)


def normalize_url(url: str) -> str:
    """Strip the query string so the same file always has the same id."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def stable_file_id(url: str) -> str:
    return hashlib.sha1(normalize_url(url).encode("utf-8")).hexdigest()


def name_from_url(url: str) -> str:
    return normalize_url(url).split("/")[-1]


def padded_bbox(geometry, pad_deg: float) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = geometry.bounds
    return float(minx - pad_deg), float(miny - pad_deg), float(maxx + pad_deg), float(maxy + pad_deg)


def cmr_search_urls(
    *,
    concept_id: str,
    bbox: tuple[float, float, float, float],
    date_range: tuple[str, str],
    layer: str = "B01_WTR",
    page_size: int = 2000,
    max_pages: int = 2000,
    timeout: float = 120,
) -> list[str]:
    """Matching GeoTIFF URLs from CMR granules.json."""
    start_date, end_date = date_range
    layer_pat = re.compile(re.escape(layer) + r"\.tif(f)?($|\?)", re.IGNORECASE)
    urls: list[str] = []
    seen: set[str] = set()
    for page_num in range(1, max_pages + 1):
        query = urlencode(
            {
                "concept_id": concept_id,
                "temporal": f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
                "bounding_box": ",".join(map(str, bbox)),
                "page_size": page_size,
                "page_num": page_num,
            }
        )
        req = Request(f"{CMR_GRANULES_JSON}?{query}", headers={"Accept": "application/json"})
        with urlopen(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        entries = (doc.get("feed", {}) or {}).get("entry", []) or []
        if not entries:
            break
        for entry in entries:
            for link in entry.get("links") or []:
                if not isinstance(link, dict):
                    continue
                href = link.get("href", "")
                if not re.search(r"data#$", link.get("rel", "")) or not _TIF_RE.search(href) or not layer_pat.search(href):
                    continue
                if href not in seen:
                    seen.add(href)
                    urls.append(href)
    return urls


def build_manifest(catalog, product: str, settings: DownloadSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """files (one row per unique URL) and links (reservoir x file)."""
    files_rows, links_rows = [], []
    cache: dict[tuple, list[str]] = {}
    for _, row in catalog.iterrows():
        if row.geometry is None or row.geometry.is_empty:
            continue
        bbox = padded_bbox(row.geometry, settings.bbox_pad_deg)
        key = (product, settings.date_range(product), settings.layer, tuple(round(x, 6) for x in bbox))
        if key not in cache:
            cache[key] = cmr_search_urls(
                concept_id=CONCEPT_ID[product],
                bbox=bbox,
                date_range=settings.date_range(product),
                layer=settings.layer,
                page_size=settings.page_size,
            )
        for url in cache[key]:
            fname = name_from_url(url)
            file_id = stable_file_id(url)
            links_rows.append({"reservoir_slug": row["slug"], "product": product, "file_id": file_id, "url": url})
            files_rows.append(
                {"file_id": file_id, "product": product, "url": url, "fname": fname, "tile_id": tile_of(fname), "status": "pending"}
            )
    links = pd.DataFrame(links_rows, columns=["reservoir_slug", "product", "file_id", "url"]).drop_duplicates()
    files = pd.DataFrame(files_rows, columns=["file_id", "product", "url", "fname", "tile_id", "status"]).drop_duplicates("file_id")
    if not links.empty:
        refs = links.groupby("file_id")["reservoir_slug"].nunique().rename("n_reservoirs_ref")
        files = files.merge(refs, on="file_id", how="left")
    return files, links


def download_granule(url: str, dest: Path, retries: int = 5) -> tuple[str, str]:
    """curl with ~/.netrc and the URS cookie jar; written as .part, then renamed."""
    if dest.exists():
        return "SKIP", str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    cookies = str(Path.home() / ".urs_cookies")
    cmd = [
        "curl", "-sSL", "-L", "-n", "-c", cookies, "-b", cookies,
        "--retry", str(retries), "--retry-delay", "3", "-w", "%{http_code}", "-o", str(tmp), url,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    code = out.stdout.strip()[-3:]
    if out.returncode == 0 and code.startswith("2"):
        tmp.replace(dest)
        return "OK", str(dest)
    tmp.unlink(missing_ok=True)
    return f"FAIL {code or out.returncode}", url


def download_to_tile_store(files: pd.DataFrame, links: pd.DataFrame, root: Path, product: str, settings: DownloadSettings) -> pd.DataFrame:
    """Download each unique granule once into the tile store, then write each reservoir's index."""
    tasks = [(row.url, granule_path(root, product, row.fname)) for row in files.itertuples(index=False)]
    with ThreadPoolExecutor(max_workers=max(1, settings.n_workers)) as ex:
        results = list(ex.map(lambda t: download_granule(t[0], t[1], settings.curl_retries), tasks))
    log = pd.DataFrame(results, columns=["status", "path_or_url"])
    have = {row.fname for row in files.itertuples(index=False) if granule_path(root, product, row.fname).exists()}
    fname_by_id = dict(zip(files["file_id"], files["fname"]))
    for slug, group in links.groupby("reservoir_slug"):
        names = sorted({fname_by_id[f] for f in group["file_id"] if fname_by_id.get(f) in have})
        write_index(root, product, str(slug), names)
    return log


def run_download(cfg: dict[str, Any], args) -> int:
    """``python -m global_opera download``: search CMR for the catalog and fill the tile store."""
    from .catalog import CatalogSpec, load_catalog, requested_slugs
    from .tile_store import tile_store_root

    settings = DownloadSettings.from_cfg(cfg)
    if args.workers:
        settings.n_workers = int(args.workers)
    catalog = load_catalog(CatalogSpec.from_cfg(cfg))
    slugs = requested_slugs(cfg, args.slug)
    if slugs:
        catalog = catalog[catalog["slug"].isin(set(slugs))]
    root = tile_store_root(cfg)
    manifest_root = root / "_manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    products = ["hls", "s1"] if args.product == "all" else [args.product]
    for product in products:
        files, links = build_manifest(catalog, product, settings)
        files.to_parquet(manifest_root / f"files_{product}_{stamp}.parquet", index=False)
        links.to_parquet(manifest_root / f"links_{product}_{stamp}.parquet", index=False)
        print(f"{product}: {len(catalog)} reservoir(s), {len(files)} unique granules, {len(links)} links", flush=True)
        if args.search_only:
            continue
        log = download_to_tile_store(files, links, root, product, settings)
        log.to_csv(manifest_root / f"download_{product}_{stamp}.csv", index=False)
        print(f"{product}: {log['status'].value_counts().to_dict()}", flush=True)
    return 0
