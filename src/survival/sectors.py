"""Map a BDC's free-text industry label to one of 13 sector buckets (MF772 pooled-curve cells).

Each fund uses its own labels (GICS names, S&P names, Moody's names, or its own). The buckets are
close to GICS sectors, with software split out because it is a fifth of BDC lending. The first
bucket whose keyword appears in the lower-cased text wins, so the order below matters: specific
words come before broad ones ("health care technology" is health care, not software).
"""
from __future__ import annotations

import re

BUCKETS: list[tuple[str, tuple[str, ...]]] = [
    ("health_care", ("health", "pharma", "biotech", "medical", "life science", "dental",
                     "veterinar", "hospital", "clinic", "physician", "behavioral")),
    ("software_it", ("software", "information technology", "it services", "internet",
                     "technology", "data processing", "computer", "semiconductor", "electronic",
                     "cyber", "saas", "tech ")),
    ("financials", ("financ", "insurance", "bank", "capital markets", "asset management",
                    "diversified financial", "specialty finance", "reinsurance", "broker")),
    ("media_telecom", ("media", "telecom", "communication", "broadcast", "publishing",
                       "advertising", "entertainment", "wireless", "cable")),
    ("consumer", ("consumer", "retail", "restaurant", "hotel", "leisure", "gaming", "education",
                  "apparel", "textile", "household", "personal", "automotive", "auto ",
                  "beverage", "food", "grocery", "hospitality", "sport", "fitness", "travel",
                  "durable", "luxury", "pet", "franchise")),
    ("energy_utilities", ("energy", "oil", "gas", "utilit", "power", "renewable", "electric",
                          "coal", "midstream")),
    ("materials", ("chemical", "material", "packaging", "container", "metal", "mining", "steel",
                   "paper", "forest", "plastic", "glass")),
    ("industrials", ("industrial", "aerospace", "defense", "machinery", "manufactur",
                     "building", "construction", "engineering", "transport", "logistic",
                     "airline", "trucking", "marine", "rail", "capital goods", "equipment",
                     "distribut", "environmental", "waste", "electrical")),
    ("business_services", ("business service", "commercial service", "professional service",
                           "services:", "staffing", "consulting", "outsourc", "marketing",
                           "human resource", "research", "security service", "facilit",
                           "diversified service", "support service", "services")),
    ("real_estate", ("real estate", "reit", "property", "properties", "housing", "homebuild")),
    ("government_other", ("government", "sovereign", "municipal", "nonprofit", "non-profit")),
    ("agriculture", ("agricult", "farm", "crop", "fishing")),
    ("diversified_other", ("diversified", "conglomerate", "holding compan", "multi-sector")),
]
_COMPILED = [(name, re.compile("|".join(re.escape(k) for k in keys))) for name, keys in BUCKETS]


def sector_of(text: str | None) -> str | None:
    """The bucket for an industry label, or None when no keyword matches."""
    if not isinstance(text, str) or not text:
        return None
    low = text.lower()
    for name, pattern in _COMPILED:
        if pattern.search(low):
            return name
    return None
