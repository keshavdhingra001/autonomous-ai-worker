"""Generate the synthetic invoice set in data/invoices/ plus data/ground_truth.json.

Every file exists to exercise one behaviour (see the `case` field). All data is fictional.
Run:  .venv/bin/python scripts/make_invoices.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parent.parent / "data" / "invoices"
RULE = "-" * 64
BILL_TO = "Bill To: Centralign Demo Co., 14 Harbour Road, Pune"
FOOTER = "SYNTHETIC TEST DOCUMENT - not a real invoice."


def standard(vendor, address, number, inv_date, due, items, tax_label, tax, total, subtotal=None):
    subtotal = subtotal or f"{sum(float(t.replace(',', '')) for *_, t in items):,.2f}"
    lines = [vendor, address, RULE, "INVOICE", f"Invoice Number: {number}", f"Invoice Date:   {inv_date}"]
    if due:
        lines.append(f"Due Date:       {due}")
    lines += [BILL_TO, "", f"{'Description':<30}{'Qty':>5}{'Unit Price':>14}{'Line Total':>15}"]
    lines += [f"{d:<30}{q:>5}{u:>14}{t:>15}" for d, q, u, t in items]
    lines += [
        RULE,
        f"{'Subtotal:':<49}{subtotal:>15}",
        f"{tax_label + ':':<49}{tax:>15}",
        f"{'Total Due:':<45}{'USD ' + total:>19}",
        "",
        "Thank you for your business.",
        FOOTER,
    ]
    return lines


INVOICES = [
    {
        "file": "acme_corp_INV-1041.pdf",
        "case": "older Acme Corp invoice (must NOT be picked as latest)",
        "lines": standard("ACME CORP", "221 Industrial Way, Springfield", "INV-1041", "2026-08-14",
                          "2026-09-13", [("Steel brackets", "120", "15.00", "1,800.00"),
                                         ("Mounting kits", "40", "25.00", "1,000.00")],
                          "Tax (13.6%)", "380.00", "3,180.00"),
        "truth": {"vendor": "Acme Corp", "invoice_number": "INV-1041", "amount": "3180.00",
                  "currency": "USD", "invoice_date": "2026-08-14", "due_date": "2026-09-13"},
    },
    {
        "file": "acme_corp_INV-1057.pdf",
        "case": "happy path: latest Acme Corp invoice",
        "lines": standard("ACME CORP", "221 Industrial Way, Springfield", "INV-1057", "2026-09-28",
                          "2026-10-28", [("Steel brackets", "150", "15.00", "2,250.00"),
                                         ("Installation", "1", "1,500.00", "1,500.00")],
                          "Tax", "500.00", "4,250.00"),
        "truth": {"vendor": "Acme Corp", "invoice_number": "INV-1057", "amount": "4250.00",
                  "currency": "USD", "invoice_date": "2026-09-28", "due_date": "2026-10-28"},
    },
    {
        "file": "acme_industries_AI-7781.txt",
        "case": "second vendor matching 'Acme' -> clarification",
        "lines": standard("ACME INDUSTRIES", "9 Foundry Lane, Shelbyville", "AI-7781", "2026-09-30",
                          "2026-10-30", [("Hydraulic hose", "60", "30.00", "1,800.00")],
                          "Tax", "120.00", "1,920.00"),
        "truth": {"vendor": "Acme Industries", "invoice_number": "AI-7781", "amount": "1920.00",
                  "currency": "USD", "invoice_date": "2026-09-30", "due_date": "2026-10-30"},
    },
    {
        "file": "globex_GX-2210.txt",
        "case": "messy layout: different labels, distractor amounts, two dates on one line",
        "lines": [
            "From: Globex Ltd",
            "Accounts Receivable | billing@globex.example | +1 555 0100",
            "Statement / Invoice #GX-2210",
            "",
            "Bill Date: Sep 30, 2026        Payment Due: 30 Oct 2026",
            "Customer: Centralign Demo Co. (acct 7731)",
            "",
            "Previous balance ................. $1,000.00",
            "Payment received, thank you ...... -$1,000.00",
            "",
            "Current charges",
            "  Consulting, 12 h @ 175.00 ........ 2,100.00",
            "  Travel ............................ 660.50",
            "Subtotal 2,760.50",
            "Sales tax 220.00",
            "Balance Due: $2,980.50",
            "Please pay by the due date. Late fee 1.5%/month.",
            FOOTER,
        ],
        "truth": {"vendor": "Globex Ltd", "invoice_number": "GX-2210", "amount": "2980.50",
                  "currency": "USD", "invoice_date": "2026-09-30", "due_date": "2026-10-30"},
    },
    {
        "file": "initech_IN-559.pdf",
        "case": "no due date and no payment terms -> clarification",
        "lines": standard("INITECH SOLUTIONS", "1 Office Park, Austin", "IN-559", "September 15, 2026",
                          None, [("Printer maintenance", "4", "300.00", "1,200.00")],
                          "Tax (15%)", "180.00", "1,380.00"),
        "truth": {"vendor": "Initech Solutions", "invoice_number": "IN-559", "amount": "1380.00",
                  "currency": "USD", "invoice_date": "2026-09-15", "due_date": None},
        "issues": ["missing due_date"],
    },
    {
        "file": "umbrella_US-3301.txt",
        "case": "subtotal + tax != total -> clarification",
        "lines": standard("UMBRELLA SUPPLIES", "77 Raccoon Street, Midwest City", "US-3301", "2026-09-20",
                          "2026-10-20", [("Lab gloves (boxes)", "200", "10.00", "2,000.00")],
                          "Tax (8%)", "160.00", "2,260.00"),
        "truth": {"vendor": "Umbrella Supplies", "invoice_number": "US-3301", "amount": "2260.00",
                  "currency": "USD", "invoice_date": "2026-09-20", "due_date": "2026-10-20"},
        "issues": ["subtotal + tax != total"],
    },
    {
        "file": "zenith_ZT-0912.pdf",
        "case": "amount above approval threshold -> approval gate",
        "lines": standard("ZENITH TRADERS", "5 Market Square, Riverton", "ZT-0912", "2026-10-02",
                          "2026-11-01", [("Industrial chiller", "1", "17,000.00", "17,000.00")],
                          "Tax", "1,500.00", "18,500.00"),
        "truth": {"vendor": "Zenith Traders", "invoice_number": "ZT-0912", "amount": "18500.00",
                  "currency": "USD", "invoice_date": "2026-10-02", "due_date": "2026-11-01"},
    },
    {
        "file": "stark_SL-120.txt",
        "case": "older readable Stark invoice (newer one is corrupt)",
        "lines": standard("STARK LOGISTICS", "3 Dock Road, Port Vale", "SL-120", "2026-07-01",
                          "2026-07-31", [("Freight (pallets)", "8", "75.00", "600.00")],
                          "Tax", "40.00", "640.00"),
        "truth": {"vendor": "Stark Logistics", "invoice_number": "SL-120", "amount": "640.00",
                  "currency": "USD", "invoice_date": "2026-07-01", "due_date": "2026-07-31"},
    },
    {
        "file": "stark_SL-131.pdf",
        "case": "corrupt PDF -> must not silently fall back to an older invoice",
        "corrupt": True,
    },
]


def write_pdf(path: Path, lines: list[str]) -> None:
    pdf = FPDF()
    pdf.set_creation_date(datetime(2026, 10, 1))
    pdf.add_page()
    pdf.set_font("Courier", size=9)
    for line in lines:
        pdf.cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    truth = {}
    for inv in INVOICES:
        path = OUT / inv["file"]
        if inv.get("corrupt"):
            path.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
                             b"2 0 obj\n<< /Type /Pa")  # truncated mid-object, no xref/trailer
            continue
        if path.suffix == ".pdf":
            write_pdf(path, inv["lines"])
        else:
            path.write_text("\n".join(inv["lines"]) + "\n", encoding="utf-8")
        truth[inv["file"]] = {**inv["truth"], "case": inv["case"], "issues": inv.get("issues", [])}
    (OUT.parent / "ground_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(INVOICES)} documents to {OUT} and data/ground_truth.json")


if __name__ == "__main__":
    main()
