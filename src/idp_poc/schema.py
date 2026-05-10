"""ML-2.1: Field extraction schema definitions per customs document type."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class FieldType(str, Enum):
    STRING = "string"
    DATE = "date"
    NUMBER = "number"
    HS_CODE = "hs_code"
    CURRENCY = "currency"
    REFERENCE = "reference"


@dataclass
class FieldDef:
    name: str
    description: str
    field_type: FieldType
    validation_rule: Optional[str] = None   # regex or range spec
    example_value: Optional[str] = None
    required: bool = False
    fuzzy_tolerance: Optional[str] = None   # e.g. "date_1day", "numeric_1pct"


@dataclass
class DocumentTypeSchema:
    doc_type: str
    description: str
    fields: List[FieldDef] = field(default_factory=list)

    def field_names(self) -> List[str]:
        return [f.name for f in self.fields]


# ---------------------------------------------------------------------------
# Predefined schemas for 4 customs document types
# ---------------------------------------------------------------------------

BILL_OF_LADING = DocumentTypeSchema(
    doc_type="bill_of_lading",
    description="Bill of Lading — transport document issued by a carrier",
    fields=[
        FieldDef("bol_number", "Bill of Lading reference number",
                 FieldType.REFERENCE, required=True),
        FieldDef("shipper_name", "Name of the shipper/consignor",
                 FieldType.STRING, required=True),
        FieldDef("consignee_name", "Name of the consignee/receiver",
                 FieldType.STRING, required=True),
        FieldDef("notify_party", "Name of notify party",
                 FieldType.STRING, required=False),
        FieldDef("port_of_loading", "Port where cargo is loaded",
                 FieldType.STRING, required=True),
        FieldDef("port_of_discharge", "Port where cargo is discharged",
                 FieldType.STRING, required=True),
        FieldDef("vessel_name", "Name of the vessel",
                 FieldType.STRING, required=True),
        FieldDef("voyage_number", "Voyage reference number",
                 FieldType.REFERENCE, required=False),
        FieldDef("date_of_issue", "Date the BOL was issued",
                 FieldType.DATE, required=True,
                 fuzzy_tolerance="date_1day"),
        FieldDef("place_of_receipt", "Place where cargo was received",
                 FieldType.STRING, required=False),
        FieldDef("gross_weight_kg", "Gross weight in kilograms",
                 FieldType.NUMBER, required=True,
                 fuzzy_tolerance="numeric_1pct"),
        FieldDef("container_numbers", "Container identification numbers",
                 FieldType.REFERENCE, required=False),
        FieldDef("number_of_packages", "Total number of packages",
                 FieldType.NUMBER, required=True),
    ],
)

CUSTOMS_DECLARATION = DocumentTypeSchema(
    doc_type="customs_declaration",
    description="Customs Declaration / Entry form",
    fields=[
        FieldDef("declaration_number", "Customs declaration reference number",
                 FieldType.REFERENCE, required=True),
        FieldDef("declaration_date", "Date of declaration",
                 FieldType.DATE, required=True, fuzzy_tolerance="date_1day"),
        FieldDef("declarant_name", "Name of the declarant/broker",
                 FieldType.STRING, required=True),
        FieldDef("importer_name", "Name of the importer of record",
                 FieldType.STRING, required=True),
        FieldDef("exporter_name", "Name of the exporter",
                 FieldType.STRING, required=True),
        FieldDef("country_of_origin", "Country where goods originated",
                 FieldType.STRING, required=True),
        FieldDef("country_of_destination", "Destination country",
                 FieldType.STRING, required=True),
        FieldDef("hs_codes", "Harmonized System commodity codes",
                 FieldType.HS_CODE, required=True),
        FieldDef("declared_value", "Total declared customs value",
                 FieldType.CURRENCY, required=True,
                 fuzzy_tolerance="numeric_1pct"),
        FieldDef("currency_code", "Currency of declared value (ISO 4217)",
                 FieldType.STRING, required=True,
                 validation_rule="^[A-Z]{3}$"),
        FieldDef("gross_mass_kg", "Total gross mass in kilograms",
                 FieldType.NUMBER, required=True,
                 fuzzy_tolerance="numeric_1pct"),
        FieldDef("net_mass_kg", "Net mass in kilograms",
                 FieldType.NUMBER, required=False,
                 fuzzy_tolerance="numeric_1pct"),
        FieldDef("transport_mode", "Mode of transport (sea/road/rail/air)",
                 FieldType.STRING, required=True),
        FieldDef("incoterms", "Incoterms code (e.g. FOB, CIF)",
                 FieldType.STRING, required=False,
                 validation_rule="^(FOB|CIF|CFR|DDP|DAP|EXW|FCA|CPT|CIP|DAT|DAP|FAS)$"),
    ],
)

COMMERCIAL_INVOICE = DocumentTypeSchema(
    doc_type="commercial_invoice",
    description="Commercial Invoice — seller's bill for goods shipped",
    fields=[
        FieldDef("invoice_number", "Invoice reference number",
                 FieldType.REFERENCE, required=True),
        FieldDef("invoice_date", "Date the invoice was issued",
                 FieldType.DATE, required=True, fuzzy_tolerance="date_1day"),
        FieldDef("seller_name", "Name of the seller/exporter",
                 FieldType.STRING, required=True),
        FieldDef("buyer_name", "Name of the buyer/importer",
                 FieldType.STRING, required=True),
        FieldDef("seller_address", "Address of seller",
                 FieldType.STRING, required=False),
        FieldDef("buyer_address", "Address of buyer",
                 FieldType.STRING, required=False),
        FieldDef("total_invoice_value", "Total value of the invoice",
                 FieldType.CURRENCY, required=True,
                 fuzzy_tolerance="numeric_1pct"),
        FieldDef("currency_code", "Currency of invoice (ISO 4217)",
                 FieldType.STRING, required=True,
                 validation_rule="^[A-Z]{3}$"),
        FieldDef("payment_terms", "Payment terms (e.g. net 30)",
                 FieldType.STRING, required=False),
        FieldDef("incoterms", "Incoterms code",
                 FieldType.STRING, required=False),
        FieldDef("country_of_origin", "Country of origin of goods",
                 FieldType.STRING, required=True),
        FieldDef("line_items_count", "Number of line items on invoice",
                 FieldType.NUMBER, required=False),
        FieldDef("hs_codes", "HS codes listed on invoice",
                 FieldType.HS_CODE, required=False),
    ],
)

PACKING_LIST = DocumentTypeSchema(
    doc_type="packing_list",
    description="Packing List — details of package contents and dimensions",
    fields=[
        FieldDef("packing_list_number", "Packing list reference number",
                 FieldType.REFERENCE, required=False),
        FieldDef("related_invoice_number", "Associated invoice number",
                 FieldType.REFERENCE, required=True),
        FieldDef("shipper_name", "Name of the shipper",
                 FieldType.STRING, required=True),
        FieldDef("consignee_name", "Name of the consignee",
                 FieldType.STRING, required=True),
        FieldDef("date_of_issue", "Date the packing list was issued",
                 FieldType.DATE, required=False, fuzzy_tolerance="date_1day"),
        FieldDef("total_packages", "Total number of packages",
                 FieldType.NUMBER, required=True),
        FieldDef("total_gross_weight_kg", "Total gross weight",
                 FieldType.NUMBER, required=True,
                 fuzzy_tolerance="numeric_1pct"),
        FieldDef("total_net_weight_kg", "Total net weight",
                 FieldType.NUMBER, required=False,
                 fuzzy_tolerance="numeric_1pct"),
        FieldDef("total_volume_cbm", "Total volume in cubic meters",
                 FieldType.NUMBER, required=False,
                 fuzzy_tolerance="numeric_1pct"),
        FieldDef("container_numbers", "Container numbers",
                 FieldType.REFERENCE, required=False),
        FieldDef("package_types", "Types of packages (pallets, cartons, etc.)",
                 FieldType.STRING, required=False),
        FieldDef("marks_and_numbers", "Shipping marks",
                 FieldType.STRING, required=False),
    ],
)

# Registry of all supported schemas
SCHEMAS: Dict[str, DocumentTypeSchema] = {
    s.doc_type: s for s in [
        BILL_OF_LADING,
        CUSTOMS_DECLARATION,
        COMMERCIAL_INVOICE,
        PACKING_LIST,
    ]
}


def get_schema(doc_type: str) -> DocumentTypeSchema:
    if doc_type not in SCHEMAS:
        raise KeyError(f"Unknown document type: {doc_type}. Known: {list(SCHEMAS)}")
    return SCHEMAS[doc_type]


def get_generic_schema() -> DocumentTypeSchema:
    """Fallback schema with common fields across all customs documents."""
    return DocumentTypeSchema(
        doc_type="generic",
        description="Generic customs document — fallback extraction",
        fields=[
            FieldDef("reference_number", "Any reference number found",
                     FieldType.REFERENCE, required=False),
            FieldDef("document_date", "Any date found on the document",
                     FieldType.DATE, required=False, fuzzy_tolerance="date_1day"),
            FieldDef("party_names", "Company/person names mentioned",
                     FieldType.STRING, required=False),
            FieldDef("monetary_values", "Any monetary values mentioned",
                     FieldType.CURRENCY, required=False),
            FieldDef("hs_codes", "Any HS codes found",
                     FieldType.HS_CODE, required=False),
            FieldDef("weights_kg", "Any weights in kilograms",
                     FieldType.NUMBER, required=False),
        ],
    )
