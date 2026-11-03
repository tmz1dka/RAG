#!/usr/bin/env python3
"""Download the FIA 2026 Formula 1 Regulations and record a corpus manifest.

The FIA revises these documents constantly — Section C reached Issue 21 during
2026 alone — so the manifest captures the exact issue, revision date and
SHA-256 of every file. That is what makes an answer's citation meaningful: an
article number alone is ambiguous across issues.

The PDFs are FIA copyright and are deliberately not committed; `data/` is
gitignored and this script reproduces its contents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

FIA_BASE = "https://www.fia.com/system/files/documents"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"


@dataclass(frozen=True)
class Regulation:
    """One published section of the FIA Formula 1 Regulations."""

    section: str
    title: str
    doc_type: str
    season: int
    issue: int
    revision_date: str
    remote_name: str

    @property
    def url(self) -> str:
        return f"{FIA_BASE}/{self.remote_name}"

    @property
    def local_name(self) -> str:
        """Stable local filename, independent of the FIA's naming quirks."""

        return f"{self.season}-section-{self.section.lower()}-{self.doc_type}-iss{self.issue:02d}.pdf"

    @property
    def display_name(self) -> str:
        return f"{self.season} F1 Regulations — Section {self.section} [{self.title}]"


# Verified live on 2026-11-03. Re-check fia.com/regulation/category/110 for
# newer issues; `--check` reports whether these are still the published ones.
REGULATIONS: list[Regulation] = [
    Regulation(
        section="A",
        title="General Provisions",
        doc_type="general",
        season=2026,
        issue=3,
        revision_date="2026-06-25",
        remote_name="fia_2026_f1_regulations_-_section_a_general_provisions_-_iss_03_-_2026-06-25.pdf",
    ),
    Regulation(
        section="B",
        title="Sporting",
        doc_type="sporting",
        season=2026,
        issue=9,
        revision_date="2026-10-01",
        remote_name="fia_2026_f1_regulations_-_section_b_sporting_-_iss_09_-_2026-10-01.pdf",
    ),
    Regulation(
        section="C",
        title="Technical",
        doc_type="technical",
        season=2026,
        issue=21,
        revision_date="2026-10-19",
        remote_name="fia_2026_f1_regulations_-_section_c_technical_-_iss_21_-_2026-10-19.pdf",
    ),
    Regulation(
        section="D",
        title="Financial - F1 Teams",
        doc_type="financial_teams",
        season=2026,
        issue=8,
        revision_date="2026-10-01",
        remote_name="fia_2026_f1_regulations_-_section_d_financial_-_f1_teams_-_iss_08_-_2026-10-01.pdf",
    ),
    Regulation(
        section="E",
        title="Financial - PU Manufacturers",
        doc_type="financial_pu",
        season=2026,
        issue=7,
        revision_date="2026-10-19",
        remote_name="fia_2026_f1_regulations_-_section_e_financial_-_pu_manufacturers_-_iss_07_-_2026-10-19.pdf",
    ),
    Regulation(
        section="F",
        title="Operational",
        doc_type="operational",
        season=2026,
        issue=11,
        revision_date="2026-10-01",
        remote_name="fia_2026_f1_regulations_-_section_f_operational_-_iss_11_-_2026-10-01.pdf",
    ),
]


def sha256_of(path: Path) -> str:
    """Hash a file in chunks so large PDFs do not load into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(reg: Regulation, dest: Path, timeout: int) -> None:
    """Download one regulation PDF, verifying it really is a PDF."""

    request = urllib.request.Request(
        reg.url,
        headers={"User-Agent": "f1-regs-rag/1.0 (+https://github.com/tmz1dka/RAG)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_type = (response.headers.get("Content-Type") or "").lower()
        if "pdf" not in content_type:
            raise ValueError(
                f"expected a PDF but server sent Content-Type={content_type!r}"
            )
        payload = response.read()

    if not payload.startswith(b"%PDF"):
        raise ValueError("downloaded bytes are not a PDF (missing %PDF header)")

    dest.write_bytes(payload)


def load_manifest() -> dict[str, dict]:
    """Return the existing manifest keyed by local filename, if any."""

    if not MANIFEST_PATH.exists():
        return {}
    try:
        raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return {entry["local_name"]: entry for entry in raw.get("documents", [])}


def check_only(timeout: int) -> int:
    """Report whether each recorded URL is still reachable, without downloading."""

    failures = 0
    for reg in REGULATIONS:
        request = urllib.request.Request(reg.url, method="HEAD")
        request.add_header("User-Agent", "f1-regs-rag/1.0")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = response.status
            print(f"  [{status}] Section {reg.section} iss{reg.issue:02d}")
        except urllib.error.HTTPError as exc:
            failures += 1
            print(f"  [{exc.code}] Section {reg.section} iss{reg.issue:02d} — {reg.url}")
        except Exception as exc:  # noqa: BLE001 - surface any transport error plainly
            failures += 1
            print(f"  [ERR] Section {reg.section}: {type(exc).__name__}: {exc}")
    if failures:
        print(
            f"\n{failures} document(s) unreachable. The FIA may have published a newer "
            "issue — check fia.com/regulation/category/110 and update REGULATIONS."
        )
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if the file is present."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify the URLs still resolve; download nothing.",
    )
    parser.add_argument("--timeout", type=int, default=60, help="Per-request timeout.")
    args = parser.parse_args()

    if args.check:
        return check_only(args.timeout)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    previous = load_manifest()
    documents: list[dict] = []

    for reg in REGULATIONS:
        dest = DATA_DIR / reg.local_name
        reused = False

        if dest.exists() and not args.force:
            known = previous.get(reg.local_name)
            if known and known.get("sha256") == sha256_of(dest):
                reused = True
            elif known:
                print(f"  ! {reg.local_name} changed on disk — re-downloading")

        if not reused:
            print(f"  ↓ {reg.display_name} (Iss {reg.issue:02d})")
            try:
                fetch(reg, dest, args.timeout)
            except Exception as exc:  # noqa: BLE001 - one bad URL should name itself
                print(f"    FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
                print(f"    URL: {reg.url}", file=sys.stderr)
                return 1
        else:
            print(f"  = {reg.local_name} (cached, hash matches)")

        documents.append(
            {
                **{k: v for k, v in asdict(reg).items() if k != "remote_name"},
                "local_name": reg.local_name,
                "display_name": reg.display_name,
                "url": reg.url,
                "bytes": dest.stat().st_size,
                "sha256": sha256_of(dest),
            }
        )

    MANIFEST_PATH.write_text(
        json.dumps(
            {
                "corpus": "FIA Formula 1 Regulations",
                "season": 2026,
                "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "documents": documents,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    total_mb = sum(doc["bytes"] for doc in documents) / 1_048_576
    print(f"\n{len(documents)} documents, {total_mb:.1f} MB total")
    print(f"Manifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
