"""File discovery and reading, confined to the configured documents folder.

Memory guards: files above `max_document_bytes` are refused, PDFs are read for at most
`max_pdf_pages` pages, and text is capped at `max_text_chars`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

from worker.config import Config
from worker.domain import display_vendor, norm_invoice_number, norm_vendor, parse_date
from worker.schemas import Option, ToolResult
from worker.tools.base import USER_ONLY, Tool, ToolContext
from worker.tools.extract import rules_extract

SUPPORTED = {".pdf", ".txt", ".md"}
logging.getLogger("pypdf").setLevel(logging.ERROR)  # damaged files are reported via DocumentError


class DocumentError(Exception):
    pass


def resolve_document(path: str, cfg: Config) -> Path:
    root = cfg.paths.documents_dir.resolve()
    p = Path(path)
    p = (p if p.is_absolute() else root / p).resolve()
    if not p.is_relative_to(root):
        raise DocumentError(f"{path!r} is outside the documents folder")
    if not p.is_file():
        raise DocumentError(f"no such document: {path!r}")
    return p


def load_text(path: Path, cfg: Config) -> str:
    size = path.stat().st_size
    if size > cfg.limits.max_document_bytes:
        raise DocumentError(f"{path.name} is {size} bytes (limit {cfg.limits.max_document_bytes})")
    if path.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(path)
            pages = reader.pages[: cfg.limits.max_pdf_pages]
            text = "\n".join(page.extract_text() or "" for page in pages)
        except Exception as exc:  # pypdf raises many types for damaged files
            raise DocumentError(f"cannot parse PDF {path.name}: {type(exc).__name__}: {exc}") from exc
    elif path.suffix.lower() in SUPPORTED:
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        raise DocumentError(f"unsupported file type {path.suffix!r}")
    if not text.strip():
        raise DocumentError(f"{path.name} has no extractable text (scanned image? OCR is not supported)")
    return text[: cfg.limits.max_text_chars]


@dataclass
class DocMeta:
    path: str
    vendor: str | None
    invoice_number: str | None
    invoice_date: str | None  # ISO date, or None when unreadable


def scan_documents(cfg: Config) -> tuple[list[DocMeta], list[dict]]:
    """Light metadata for every supported file. Returns (readable, unreadable)."""
    root = cfg.paths.documents_dir
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    docs, unreadable = [], []
    for p in files[: cfg.limits.max_files_scanned]:
        try:
            ext = rules_extract(load_text(p, cfg))
        except DocumentError as exc:
            unreadable.append({"path": p.name, "error": str(exc)})
            continue
        try:
            when = parse_date(ext.invoice_date).isoformat() if ext.invoice_date else None
        except ValueError:
            when = None
        docs.append(DocMeta(p.name, display_vendor(ext.vendor) if ext.vendor else None,
                            ext.invoice_number, when))
    return docs, unreadable


class FindDocuments(Tool):
    name = "find_documents"
    description = ("Find the invoice document for a vendor in the documents folder. Picks the latest "
                   "by invoice date unless an invoice number is given. Asks when the vendor is ambiguous.")
    outputs = {"path": "document path for read_document", "vendor": "vendor on the document",
               "invoice_number": "invoice number", "invoice_date": "ISO invoice date"}

    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")
        query: str = Field(min_length=1, description="vendor name, or part of it")
        invoice_number: str | None = Field(None, description="pick this invoice instead of the latest")
        exact: bool = Field(False, description="match the vendor name exactly")
        accept_unreadable: bool = Field(False, description="proceed although some matching files are unreadable",
                                        json_schema_extra=USER_ONLY)

    def run(self, args: Args, ctx: ToolContext) -> ToolResult:
        docs, unreadable = scan_documents(ctx.cfg)
        q = norm_vendor(args.query)
        matches = [d for d in docs if d.vendor and
                   (norm_vendor(d.vendor) == q if args.exact else q in norm_vendor(d.vendor))]
        if not matches:
            known = sorted({d.vendor for d in docs if d.vendor})
            return ToolResult.fail("not_found", f"no invoices from {args.query!r} in the documents folder. "
                                                f"Vendors on file: {', '.join(known) or 'none'}")
        vendors = sorted({norm_vendor(d.vendor): d.vendor for d in matches}.values())
        if len(vendors) > 1:
            return ToolResult.ask(f"{args.query!r} matches more than one vendor. Which one did you mean?",
                                  [Option(label=v, args={"query": v, "exact": True}) for v in vendors])

        if args.invoice_number:
            number = norm_invoice_number(args.invoice_number)
            chosen = [d for d in matches if norm_invoice_number(d.invoice_number or "") == number]
            if not chosen:
                return ToolResult.fail("not_found", f"no invoice {args.invoice_number} from {vendors[0]}")
            pick, how = chosen[0], "invoice number given in the request"
        else:
            dated = sorted((d for d in matches if d.invoice_date), key=lambda d: d.invoice_date, reverse=True)
            if not dated:
                return ToolResult.fail("not_found", f"no invoice from {vendors[0]} has a readable invoice date")
            if len(dated) > 1 and dated[0].invoice_date == dated[1].invoice_date:
                tied = [d for d in dated if d.invoice_date == dated[0].invoice_date]
                return ToolResult.ask(
                    f"{len(tied)} invoices from {vendors[0]} share the latest date {dated[0].invoice_date}. Which one?",
                    [Option(label=d.invoice_number or d.path, args={"invoice_number": d.invoice_number})
                     for d in tied])
            pick, how = dated[0], "latest by invoice date"

            suspicious = [u for u in unreadable if q in norm_vendor(Path(u["path"]).stem)]
            if suspicious and not args.accept_unreadable:
                names = ", ".join(u["path"] for u in suspicious)
                return ToolResult.ask(
                    f"{names} looks like it is from {vendors[0]} but cannot be read "
                    f"({suspicious[0]['error']}). It may be the latest invoice. The latest readable one is "
                    f"{pick.invoice_number} dated {pick.invoice_date}. Use that one instead?",
                    [Option(label=f"Use {pick.invoice_number} ({pick.invoice_date})",
                            args={"accept_unreadable": True})])

        data = {"path": pick.path, "vendor": pick.vendor, "invoice_number": pick.invoice_number,
                "invoice_date": pick.invoice_date}
        selection = {**data, "how": how, "candidates": len(matches),
                     "ignored_unreadable": [u["path"] for u in unreadable
                                            if q in norm_vendor(Path(u["path"]).stem)]}
        return ToolResult.ok(data=data, facts={"selection": selection})


class ReadDocument(Tool):
    name = "read_document"
    description = "Read a document (PDF or text) from the documents folder and return its text."
    outputs = {"text": "document text", "path": "document path"}

    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")
        path: str = Field(min_length=1, description="document path from find_documents")

    def run(self, args: Args, ctx: ToolContext) -> ToolResult:
        try:
            path = resolve_document(args.path, ctx.cfg)
        except DocumentError as exc:
            return ToolResult.fail("invalid_input", str(exc))
        try:
            text = load_text(path, ctx.cfg)
        except DocumentError as exc:
            return ToolResult.fail("unreadable", str(exc))
        rel = path.relative_to(ctx.cfg.paths.documents_dir.resolve()).as_posix()
        return ToolResult.ok(data={"path": rel, "text": text, "chars": len(text)}, facts={"source_path": rel})
