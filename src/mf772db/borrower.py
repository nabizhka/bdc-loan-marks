"""Borrower names for funds whose schedule text puts headings before the company (audit 2026-11-25).

The original key (`pivot_sec_bdc_holdings.borrower_key`) takes the text before the first `|`, `,`,
`(` or ` - `. That works when the identifier starts with the company. Fifteen funds instead start
with a heading: an issuer class, a lien, a country, a percentage of net assets, an industry or a
brand. There the old key is the heading, so a whole book or sector collapses into one "borrower"
(CGBD, SLRC, PFLT, GSCR, GSBD, KBDC, HTGC), or the key carries the heading and never matches
another fund (MFIC, ADS, CCAP, TCPC, TRIN, FDUS, MSDL, NHPIF).

`name(identifier, context, vocab)`:
  * MFIC and ADS tag each row with the legal name (`industry_column`); it is used when the
    identifier contains it.
  * Pipe-separated identifiers keep the first field that is not a heading or an industry.
  * Otherwise heading phrases, share-of-net-assets percentages and separators are stripped from
    the front until nothing changes, then a leading industry (the row's own tags, or any industry
    the fund uses three or more times) and a leading brand, then a leading "and".
  * The rest is cut at the first field terminator ("Industry", "Investment Type", "Maturity",
    "First Lien", ...) and at the old separators.
Each step is undone if it leaves fewer than four letters. Funds outside FORMAT_FUNDS keep the old
key exactly.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

FORMAT_FUNDS = frozenset({"CGBD", "SLRC", "PFLT", "GSCR", "GSBD", "KBDC", "HTGC", "MFIC", "ADS",
                          "CCAP", "TCPC", "TRIN", "FDUS", "MSDL", "NHPIF"})
LEGAL_TAG = frozenset({"MFIC", "ADS", "CCAP"})

LEGAL_FORM = re.compile(r"\b(inc|llc|lp|l\.p|corp|corporation|co|ltd|the)\b\.?")
SUFFIX = re.compile(r"\b(inc|llc|lp|l\.p|corp|corporation|holdings?|co|ltd|the|parent|buyer|"
                    r"intermediate|midco|topco|bidco|acquisition|holdco)\b\.?")

LIEN = (r"(?:1st|2nd|first|second)\s+lien(?:[/\s]+(?:senior\s+secured|last[- ]out|first[- ]out))?"
        r"(?:\s+(?:bank\s+)?debt|\s+unitranche|\s+secured\s+debt|\s+senior\s+secured\s+debt)?"
        r"(?:/senior\s+secured\s+loans)?(?:\s*\(\d+\))?"
        r"|flsd|slsd|senior\s+secured\s+loans|unitranche|subordinated\s+debt|unsecured\s+debt"
        r"|asset-based\s+senior\s+secured\s+loans|equipment\s+financing")
COUNTRY = (r"us(?=\s*[-–—]\s*\d)|united\s+states|canada|united\s+kingdom|switzerland|germany|"
           r"france|netherlands|"
           r"luxembourg|australia|ireland|spain|sweden|italy|norway|denmark|finland|belgium|"
           r"jersey|cayman\s+islands|bermuda|new\s+zealand|singapore|japan|poland|austria|portugal|"
           r"israel|mexico|brazil|india|hong\s+kong|guernsey|isle\s+of\s+man|"
           r"(?:british\s+)?virgin\s+islands|puerto\s+rico|south\s+africa|czech\s+republic")
HEAD = re.compile(
    r"^(?:\s|[-–—:|,;])*(?:"
    r"\d+(?:\.\d+)?\s?%|"
    r"investments?(?:\s*[-–—]\s*|\s+in\s+)?non[- ]controlled[,/ ]+non[- ]affiliated(?:\s+portfolio"
    r"\s+companies)?|non-control/non-affiliate\s+investments|inv\s+in\s+ncna\s+prtfl\s+comp|"
    r"portfolio\s+company\s+debt\s+securities|debt\s+investments?|equity\s+investments?|"
    r"investment\s+funds?|investments?|identifier\s+\[axis\]:?|(?:non-)?affiliated\s+issuer|"
    r"issuer\s+name|subordinated?\s+debt|preferred\s+equity|common\s+equity(?:\s*/\s*warrants)?|equity\s+securities|"
    + COUNTRY + "|" + LIEN + r")(?![a-z])\.?", re.I)
TERM = re.compile(
    r"(?:\s+|(?<=[A-Za-z.])-)(?:industry\b|sr\.?\s+secured\b|revolver\b|ref\s+(?:sofr|libor|prime)\b|"
    r"class\s+[a-z0-9]+\s+(?:units|shares)\b|"
    r"investment\s+type\b|type\s+of\s+investment\b|investment\s+(?:first|second)\b|secured\s+loan\b|equipment\s+financing\b|maturity\b|acquisition\s+\d|(?:1st|2nd|first|"
    r"second)\s+lien\b|senior\s+secured\b|subordinated\b|unitranche\b|revolving\b|"
    r"(?:delayed\s+draw\s+)?term\s+loan\b|convertible\b|preferred\b|common\s+(?:stock|equity)\b|"
    r"warrants?\b|interest\s+rate\b|reference\s+rate\b|current\s+coupon\b|\(revolver\))", re.I)
# "Pye-Barker" stays whole; "-First lien" is cut by TERM
SPLIT = re.compile(r"\||,|\(| - | – | -(?=[A-Z])")
FOOTNOTE = re.compile(r"\s*\(\d+\)\s*$")
# "Zendesk Inc 1", "Cambrex Corp. 3 | Non-Affiliated Issuer": a tranche number on the name itself.
# Only when nothing but the end or a pipe follows; "Fortress Intermediate 3, Inc." keeps its 3.
TRANCHE = re.compile(r"^([^|,(]*?\S)\s+\d{1,2}\s*(\|.*)?$")
HOLDER = re.compile(r"^(?:Emerald|Verdelite) JV LP,\s*")  # BCRED loans held through its ventures
LIEN_ANY = re.compile(LIEN, re.I)
QUOTES = re.compile(r"[\"“”]")
INDUSTRY_PAREN = re.compile(r"^([^()]{3,60}?)\s*\(([^)]{3,80})\)\s*(?:[-–—]\s*)")


MIN_NAME = 3  # _letters counts one extra, so this admits two-character names (CI, YI, 2U)


def old_key(identifier: str) -> str:
    """The original rule, kept for funds outside FORMAT_FUNDS."""
    head = re.split(r"\||,|\(| - ", identifier)[0].lower()
    return re.sub(r"[^a-z0-9]", "", SUFFIX.sub("", head))


def _norm(text: str) -> str:
    """Suffix words removed. If that leaves under four characters, only legal forms (Inc, LLC) go:
    "QBS Parent Inc" and "QBS Parent, Inc." both give "qbsparent"."""
    k = re.sub(r"[^a-z0-9]", "", SUFFIX.sub("", text.lower()))
    return k if len(k) >= 4 else re.sub(r"[^a-z0-9]", "", LEGAL_FORM.sub("", text.lower()))


def _letters(text: str) -> int:
    """Letters and digits, so CF512 and WSO2 count as names; at least one letter required."""
    t = re.sub(r"[^a-z0-9]", "", text.lower())
    return len(t) + 1 if re.search(r"[a-z]", t) else 0


def _cut(text: str) -> str:
    text = text.lstrip(" -–—:|,;")
    m = TERM.search(" " + text)
    text = text[:max(m.start() - 1, 0)] if m else text
    return SPLIT.split(text)[0].strip(" -–—:,;.&")


def _strip_head(text: str) -> str:
    start, prev = text, None
    while prev != text:
        prev = text
        text = HEAD.sub("", text, count=1)
    text = text.strip(" -–—:|,;")
    return text if _letters(_cut(text)) >= MIN_NAME else start


def _strip_lead(text: str, phrases: Iterable[str]) -> str:
    """Remove the longest phrase that starts the text, if enough name is left after it."""
    low = text.lower()
    best = text
    for ph in sorted(phrases, key=len, reverse=True):
        nxt = text[len(ph):len(ph) + 1]
        # a whole phrase: "PAI Pharm" must not eat "PAI Pharma"; "ServicesThrive" is glued text
        whole = not nxt.isalnum() or (ph[-1:].islower() and nxt.isupper())
        if low.startswith(ph.lower()) and whole:
            rest = re.sub(r"^(?:\s|[-–—,:;])*(?:\([^)]*\)\s*)?(?:[-–—,:;]\s*)*(?:and\s+)?", "",
                          text[len(ph):])
            if _letters(_cut(rest)) >= MIN_NAME:
                best = rest
                break
    if best is text:
        m = INDUSTRY_PAREN.match(text)
        low_ph = {p.lower() for p in phrases}
        if m and (m.group(1).strip().lower() in low_ph or m.group(2).strip().lower() in low_ph):
            rest = text[m.end():]
            if _letters(_cut(rest)) >= MIN_NAME:
                best = rest
    return best


def _legal_ok(legal: str | None, context: list[str | None], identifier: str) -> bool:
    """Is the legal-name tag (MFIC, ADS, CCAP) really the legal name? Not when it equals the
    sector heading (CCAP sometimes tags the industry there), and not when it equals the brand
    heading (the tag then holds the brand: "Jones & Frank" before "JF Acquisition, LLC", "Zeus"
    before "Zeus Company LLC"). The exception is a brand that is the whole legal name, printed
    twice and followed by the loan terms (Maxor National Pharmacy Services, LLC)."""
    if not isinstance(legal, str) or len(legal.strip()) < 3:
        return False
    clean = FOOTNOTE.sub("", legal).strip().lower()
    low = identifier.lower()
    if clean not in low:
        return False
    def same(c: str | None) -> bool:
        return isinstance(c, str) and QUOTES.sub("", FOOTNOTE.sub("", c)).strip().lower() == clean
    if same(context[2] if len(context) > 2 else None):
        return False
    if not same(context[1] if len(context) > 1 else None):
        return True
    twice = low.find(f"{clean} {clean}")  # the whole name twice, then the loan terms
    return twice >= 0 and bool(TERM.match(" " + low[twice + 2 * len(clean) + 1:].strip()))


def name(identifier: str, context: list[str | None], vocab: frozenset[str] = frozenset(),
         ticker: str = "") -> str:
    """The company part of a format-fund identifier, before normalization. `context` is
    [industry_column, heading, sector_heading, sector_label], with None where missing."""
    legal = context[0] if context else None
    if ticker in LEGAL_TAG and _legal_ok(legal, context, identifier):
        # cut like every other key: "PPV Intermediate Holdings LLC (Vetcor)" -> "PPV ..."
        return SPLIT.split(FOOTNOTE.sub("", legal).strip())[0].strip()
    ctx = [FOOTNOTE.sub("", c).strip() for c in context
           if isinstance(c, str) and 3 <= len(c.strip()) <= 80]
    phrases = set(ctx) | set(vocab)
    phrases |= {QUOTES.sub("", p) for p in phrases}
    text = identifier
    if "|" in text:
        for field in text.split("|"):
            f = _strip_head(field.strip())
            if _letters(f) >= MIN_NAME and _norm(f) not in {_norm(x) for x in phrases} \
                    and not HEAD.match(f.strip()) and not LIEN_ANY.search(f):
                text = f
                break
    text = _strip_head(text)
    for _ in range(2):  # an industry, then a brand (MFIC/ADS rows without a legal tag)
        text = _strip_head(_strip_lead(text, phrases))
    text = re.sub(r"^and\s+", "", text, flags=re.I)
    out = _cut(text)
    return out if _letters(out) >= MIN_NAME else _cut(identifier)


def key(ticker: str, identifier: str, context: list[str | None],
        vocab: frozenset[str] = frozenset()) -> str:
    """Normalized borrower key: the new rule for FORMAT_FUNDS, the old one elsewhere. Elsewhere an
    old key under four characters (dropped by the build until 2026-11-25) keeps its suffix words."""
    identifier = HOLDER.sub("", identifier)
    m = TRANCHE.match(identifier)
    if m:
        identifier = m.group(1) + (" " + m.group(2) if m.group(2) else "")
    if ticker not in FORMAT_FUNDS:
        k = old_key(identifier)
        return k if len(k) >= 4 else _norm(re.split(r"\||,|\(| - ", identifier)[0])
    k = _norm(name(identifier, context, vocab, ticker))
    return k or old_key(identifier)


def fund_vocab(tags: Iterable[str], min_count: int = 3) -> frozenset[str]:
    """Industry tags a fund uses at least `min_count` times (brands rarely repeat that often)."""
    counts: dict[str, int] = {}
    for t in tags:
        if isinstance(t, str):
            t = FOOTNOTE.sub("", t).strip()
            if 3 <= len(t) <= 80:
                counts[t] = counts.get(t, 0) + 1
    return frozenset(t for t, n in counts.items() if n >= min_count)


CONTEXT = ["industry_column", "heading", "sector_heading", "sector_label"]


def _context(frame: pd.DataFrame) -> list[list[str | None]]:
    cols = [frame[c] if c in frame else pd.Series(None, index=frame.index) for c in CONTEXT]
    return [[v if isinstance(v, str) else None for v in row] for row in zip(*cols, strict=True)]


def industry_prefix(identifier: str, context: list[str | None]) -> str | None:
    """MFIC, ADS, CCAP: the identifier text before the brand or legal name, where the industry is
    ("Business Services HMA Health Management Associates ..." -> "Business Services")."""
    low, cut = identifier.lower(), None
    for c in context[:2]:  # legal name, brand
        if isinstance(c, str) and len(c.strip()) >= 3:
            i = low.find(FOOTNOTE.sub("", c).strip().lower())
            if i > 0 and (cut is None or i < cut):
                cut = i
    return (identifier[:cut].strip(" -–—,") or None) if cut else None


def prefixes(frame: pd.DataFrame) -> pd.Series:
    out = pd.Series(None, index=frame.index, dtype=object)
    take = frame["ticker"].isin(LEGAL_TAG).to_numpy()
    sub = frame[take]
    out[take] = [industry_prefix(i, c) for i, c in zip(sub["identifier"], _context(sub),
                                                         strict=True)]
    return out


def assign(frame: pd.DataFrame) -> pd.DataFrame:
    """borrower_key_v1 (the pivot's key, kept for the audit), borrower_name and borrower_key."""
    out = frame.rename(columns={"borrower_key": "borrower_key_v1"}) if "borrower_key" in frame \
        else frame.copy()
    cols = [c for c in CONTEXT[1:] if c in out]
    vocab: dict[str, frozenset[str]] = {
        t: fund_vocab(pd.concat([g[c] for c in cols]) if cols else [])
        for t, g in out.groupby("ticker")}
    contexts = _context(out)
    legal = _latest_legal(out, contexts)
    for i, row in enumerate(contexts):
        lg = legal.get((out["ticker"].iat[i], out["identifier"].iat[i]))
        if lg is not None:
            row[0] = lg
    names, keys, cache = [], [], {}
    for t, ident, ctx in zip(out["ticker"], out["identifier"].fillna(""), contexts,
                             strict=True):
        ck = (t, ident, tuple(ctx))
        if ck not in cache:
            clean = HOLDER.sub("", ident)
            nm = name(clean, ctx, vocab[t], t) if t in FORMAT_FUNDS \
                else re.split(r"\||,|\(| - ", clean)[0].strip()
            cache[ck] = (nm, key(t, ident, ctx, vocab[t]))
        names.append(cache[ck][0])
        keys.append(cache[ck][1])
    out["borrower_name"], out["borrower_key"] = names, keys
    # one key per (ticker, identifier): a row's headings can be another row's (shifted context)
    mode = (out.groupby(["ticker", "identifier", "borrower_key"]).size().rename("n").reset_index()
            .sort_values(["ticker", "identifier", "n", "borrower_key"],
                         ascending=[True, True, False, True])
            .drop_duplicates(["ticker", "identifier"]))
    pick = mode.set_index(["ticker", "identifier"])
    idx = pd.MultiIndex.from_frame(out[["ticker", "identifier"]])
    out["borrower_key"] = pick["borrower_key"].reindex(idx).to_numpy()
    first = out.drop_duplicates(["ticker", "identifier", "borrower_key"]).set_index(
        ["ticker", "identifier", "borrower_key"])["borrower_name"]
    out["borrower_name"] = first.reindex(pd.MultiIndex.from_frame(
        out[["ticker", "identifier", "borrower_key"]])).to_numpy()
    return out


def _latest_legal(frame: pd.DataFrame, contexts: list[list[str | None]]
                  ) -> dict[tuple[str, str], str]:
    """MFIC, ADS, CCAP: of the legal-name tags an identifier carries across filings, the one
    found latest in it. The order is industry, brand, legal name, so the brand ("Jones & Frank")
    loses to the legal name ("JF Acquisition, LLC") when a filing tags the brand instead."""
    best: dict[tuple[str, str], tuple[int, int, str]] = {}
    for t, ident, ctx in zip(frame["ticker"], frame["identifier"].fillna(""), contexts,
                             strict=True):
        lg = ctx[0]
        if t not in LEGAL_TAG or not isinstance(lg, str) or len(lg.strip()) < 3:
            continue
        if not _legal_ok(lg, ctx, ident):
            continue
        clean = FOOTNOTE.sub("", lg).strip()
        pos = ident.lower().find(clean.lower())  # first place: a brand also sits inside a name
        cand = (pos, len(clean), lg)
        if cand > best.get((t, ident), (-1, 0, "")):
            best[(t, ident)] = cand
    return {k: v[2] for k, v in best.items()}
