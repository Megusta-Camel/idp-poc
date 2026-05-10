#!/usr/bin/env python3
"""Generate architecture visualization showing BUDDIE data flow and bottlenecks."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))


def render_diagram():
    print(
        """
╔══════════════════════════════════════════════════════════════════════════════╗
║           IDP-POC ARCHITECTURE — BUDDIE DATA FLOW & BOTTLENECKS              ║
╚══════════════════════════════════════════════════════════════════════════════╝

                          BUDDIE DOCUMENT (raw text)
                          ~~~~~~~~~~~~~~~~~~~~~~~~~~
                          ".............. 312 Nashville, Rosa L. Parks
                           TN 37243-1102 AVE, 6th FL Tre Hargett
                           Secretary of State Division of Business..."
                          ~~~~~~~~~~~~~~~~~~~~~~~~~~
                                    │
                                    │  ✅  SKIP OCR — text already extracted
                                    │      (0 ms, no bottleneck here)
                                    │
                 ┌──────────────────▼──────────────────┐
                 │   STAGE 1: CLASSIFICATION             │
                 │   TF-IDF + LogisticRegression         │
                 │                                       │
                 │   Input:  full document text          │
                 │   Output: doc_type prediction         │
                 │                                       │
                 │   🔴  BOTTLENECK: UNUSABLE            │
                 │   ┌─────────────────────────────┐    │
                 │   │ ENT_type labels: 200+ unique │    │
                 │   │ values, heavily OCR-garbled: │    │
                 │   │   "DOrneStiO U_O"            │    │
                 │   │   "Domestic For-Prorrt..."   │    │
                 │   │   "f lil tAr CA og if ra..." │    │
                 │   │                              │    │
                 │   │ Classifier needs:            │    │
                 │   │  • Label normalization       │    │
                 │   │  • Minimum ~10 docs/class    │    │
                 │   │  • Consistent class names    │    │
                 │   │                              │    │
                 │   │ 🚫 CANNOT TRAIN without      │    │
                 │   │    label cleaning first       │    │
                 │   └─────────────────────────────┘    │
                 │                                       │
                 │   STATUS: SKIPPED (no valid labels)   │
                 └──────────────────┬──────────────────┘
                                    │
                                    │  Falls through to "generic" schema
                                    │
                 ┌──────────────────▼──────────────────┐
                 │   STAGE 2: EXTRACTION                 │
                 │   RegexExtractor                      │
                 │                                       │
                 │   Input:  full document text          │
                 │         + DocumentTypeSchema          │
                 │         (24 fields, FieldDef each)    │
                 │   Output: {field_name: value} pairs   │
                 │                                       │
                 │   HOW IT WORKS (per field):           │
                 │   ┌─────────────────────────────┐    │
                 │   │ FieldDef(name="ENT_name",   │    │
                 │   │   description="company name"│    │
                 │   │   field_type=STRING)        │    │
                 │   │         │                    │    │
                 │   │         ▼                    │    │
                 │   │ Split description on spaces  │    │
                 │   │ → ["company", "name"]        │    │
                 │   │         │                    │    │
                 │   │         ▼                    │    │
                 │   │ Build regex from keywords:   │    │
                 │   │  (?i)(company|name)[:.\s]*   │    │
                 │   │  ([A-Z][A-Za-z\s,.-]{2,60}) │    │
                 │   │         │                    │    │
                 │   │         ▼                    │    │
                 │   │ Scan document text for match │    │
                 │   │ → hits on RANDOM "name" or   │    │
                 │   │   "company" mentions in text │    │
                 │   └─────────────────────────────┘    │
                 └──────────────────┬──────────────────┘
                                    │
         ┌──────────────────────────┼──────────────────────────┐
         │                          │                          │
    ┌────▼────┐              ┌──────▼──────┐            ┌──────▼──────┐
    │  DATES   │              │  STRINGS     │            │  REFERENCES │
    │  36-55%  │              │  0-4% 🔴     │            │  0-1% 🔴    │
    └─────────┘              └─────────────┘            └─────────────┘
         │                          │                          │
         │                          │                          │
    ✅ WORKS                   🔴 FAILS                    🔴 FAILS
    Why: dates have          Why: "company name"        Why: ref# patterns
    universal patterns       appears 50+ times in        need field-specific
    (10/24/1974,             doc text. Regex can't       context. "ENT_number"
    Jan 15 2023)             tell WHICH occurrence       matches random IDs
                             is the ENTity's vs.         throughout doc.
                             the AGent's address.
                                    │
                         ┌──────────┼──────────┐
                         │          │          │
                    ┌────▼────┐ ┌───▼────┐ ┌───▼────┐
                    │ENT_name │ │ENT_city│ │AGT_name│
                    │  3.7%   │ │  0.0%  │ │  4.0%  │
                    └─────────┘ └────────┘ └────────┘
                         │          │          │
                    "Name:"    "City:"    "Agent:"
                    matches    matches    sometimes
                    Filing     random     finds
                    Name       cities     agent
                    label but  throughout name near
                    also hits  document   "Registered
                    on Agent              Agent" but
                    Name etc.             still 96%
                                         wrong


                 ┌──────────────────▼──────────────────┐
                 │   STAGE 3: VALIDATION                 │
                 │   Field-level type validators         │
                 │                                       │
                 │   DATE validator:                     │
                 │     ✅ Works when extraction succeeds │
                 │     ⚠️  But feeds on garbage-in data   │
                 │                                       │
                 │   STRING validator:                   │
                 │     ⚠️  Only checks non-empty          │
                 │     ⚠️  Cannot validate correctness    │
                 │                                       │
                 │   NUMBER validator:                   │
                 │     🔴 Never triggered — regex         │
                 │        extraction returns None for    │
                 │        most numeric fields            │
                 │                                       │
                 │   STATUS: MOOT (validating wrong data) │
                 └──────────────────┬──────────────────┘
                                    │
                 ┌──────────────────▼──────────────────┐
                 │   STAGE 4: JSON OUTPUT                │
                 │   format_output() → structured JSON   │
                 │                                       │
                 │   Result: technically valid JSON      │
                 │   but 95% of field values are null    │
                 │   or wrong.                           │
                 └──────────────────────────────────────┘


╔══════════════════════════════════════════════════════════════════════════════╗
║                        BOTTLENECK HEAT MAP                                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

   STAGE              THROUGHPUT        ACCURACY          SEVERITY
   ─────              ──────────        ────────          ────────
   OCR                0.0 ms/doc        N/A (skipped)     🟢 None
   Classification     ~45 ms/doc        N/A (no labels)   🔴 Blocker
   Extraction          0.4 ms/doc        4.63%            🔴 Critical
   Validation         ~0.1 ms/doc        N/A (garbage in) 🟡 Moot
   Output             ~0.1 ms/doc        N/A (serializes) 🟢 None

   ┌─────────────────────────────────────────────────────────────────┐
   │  TOTAL PIPELINE: ~0.6 ms/doc  │  MEANINGFUL DATA: ~5% of fields │
   │  SPEED:       ✅ Excellent     │  QUALITY:     🔴 Unusable       │
   └─────────────────────────────────────────────────────────────────┘


╔══════════════════════════════════════════════════════════════════════════════╗
║                    ROOT CAUSE: THE SEMANTIC GAP                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

   What the regex extractor does:       What BUDDIE actually requires:

   ┌──────────────────────────┐         ┌──────────────────────────────┐
   │ Pattern match keywords   │         │ Understand document structure │
   │ from field names against │         │ ─────────────────────────    │
   │ flat document text.      │         │                              │
   │                          │         │ "312 Nashville, Rosa L.      │
   │ "ENT_address_city"       │         │  Parks TN 37243-1102"        │
   │   → search for "city"    │         │   → This is FILE_address     │
   │   → finds any city       │         │                              │
   │                          │         │ "3009 DAVIES PLANTATI        │
   │ No concept of:           │         │  MEMPHIS, TN 38134"          │
   │  • Document layout       │         │   → This is ENT_address      │
   │  • Entity relationships  │         │                              │
   │  • Field context         │         │ "DARYLE LINDSEY              │
   │  • Proximity reasoning   │         │  3009 DAVIES PLANTATI"       │
   │                          │         │   → This is AGT (agent)      │
   └──────────────────────────┘         └──────────────────────────────┘

                    │                                    │
                    │         THE GAP                     │
                    └────────────┬───────────────────────┘
                                 │
               ┌─────────────────▼─────────────────┐
               │  Regex sees flat text.             │
               │  BUDDIE has structured entities    │
               │  (ENT vs AGT vs FILE vs GO vs KP)  │
               │  that share identical field names  │
               │  (address, city, state, zip).      │
               │                                    │
               │  Regex CANNOT disambiguate         │
               │  which "MEMPHIS, TN 38134"         │
               │  belongs to which entity.          │
               └────────────────────────────────────┘


╔══════════════════════════════════════════════════════════════════════════════╗
║                      WHAT WOULD FIX IT                                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

   OPTION 1: LLM Question-Answering Extraction (in codebase, not tested)
   ┌──────────────────────────────────────────────────────────────────┐
   │  Query:  "What is the company name?"                             │
   │  Model:   distilbert-base-uncased (QA pipeline)                  │
   │  Est:     200-500 ms/doc, requires GPU for reasonable speed      │
   │  Risk:    Still limited context window (512 tokens)              │
   └──────────────────────────────────────────────────────────────────┘

   OPTION 2: Layout-Aware Models (not in codebase)
   ┌──────────────────────────────────────────────────────────────────┐
   │  Model:   microsoft/layoutlmv3-base (mentioned in extraction.py) │
   │  Input:   Original PDF/image with bounding boxes                 │
   │  Benefit: Understands spatial relationships in document layout   │
   │  Cost:    Requires original PDFs (BUDDIE has only OCR text)      │
   └──────────────────────────────────────────────────────────────────┘

   OPTION 3: Field-Specific Keyword Mapping (quick fix)
   ┌──────────────────────────────────────────────────────────────────┐
   │  Map BUDDIE fields → actual document keywords:                   │
   │    ENT_name → "Name:" after "Filing Information" section         │
   │    AGT_name → "Registered Agent" section                         │
   │    FILE_date → "Date Filed:"                                     │
   │                                                                  │
   │  Cost:    Manual per-dataset mapping effort                      │
   │  Benefit: Fast, no GPU needed                                    │
   │  Risk:    Brittle across different document formats/states       │
   └──────────────────────────────────────────────────────────────────┘

   OPTION 4: Fine-tuned NER Model (production path)
   ┌──────────────────────────────────────────────────────────────────┐
   │  Train a token-classification model on BUDDIE labels             │
   │  (after cleaning ENT_type). Labels already have character-level  │
   │  spans — use them for BIO tagging.                               │
   │                                                                  │
   │  Cost:    2-4 weeks training + labeling cleanup                  │
   │  Benefit:  Production-grade accuracy (85-95% on clean fields)    │
   └──────────────────────────────────────────────────────────────────┘
"""
    )


if __name__ == "__main__":
    render_diagram()
