"""The common record that every competitor document is turned into."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from competesignal.definitions.product_lines import ProductLine


class DocType(StrEnum):
    RENEWAL_NOTICE = "renewal_notice"
    POLICY_SCHEDULE = "policy_schedule"
    SINGLE_QUOTE = "single_quote"
    BROKER_ROUNDUP = "broker_roundup"


class Country(StrEnum):
    HK = "HK"
    MY = "MY"
    AU = "AU"


class Currency(StrEnum):
    HKD = "HKD"
    MYR = "MYR"
    AUD = "AUD"


class TaxBasis(StrEnum):
    EXCLUSIVE = "exclusive"
    INCLUSIVE = "inclusive"
    NOT_STATED = "not_stated"


class ExtractionMethod(StrEnum):
    TEXT = "text"
    VISION = "vision"


class CheckStatus(StrEnum):
    PASSED = "passed"
    NEEDS_REVIEW = "needs_review"


class CompetitorLine(BaseModel):
    """One coverage line from one competitor document.

    A field that the document does not state is None. It is never guessed.
    """

    model_config = ConfigDict(extra="forbid")

    # Where it came from
    source_file: str
    line_no: int = Field(ge=1)
    doc_type: DocType
    extraction_method: ExtractionMethod
    model: str

    # Who
    insurer: str | None = None
    insured_name: str | None = None
    broker_name: str | None = None
    policy_number: str | None = None
    previous_policy_number: str | None = None
    country: Country | None = None
    industry_text: str | None = None
    industry_label: str | None = None

    # What is covered
    product_text: str | None = None
    product_line: ProductLine

    # Price and terms. `premium` is as printed; `premium_net` excludes tax and is used to compare.
    currency: Currency | None = None
    premium: float | None = Field(default=None, gt=0)
    premium_net: float | None = Field(default=None, gt=0)
    tax_basis: TaxBasis = TaxBasis.NOT_STATED
    tax_name: str | None = None
    tax_rate_pct: float | None = Field(default=None, ge=0, lt=100)
    limit: float | None = Field(default=None, gt=0)
    deductible: float | None = Field(default=None, ge=0)

    # Dates
    effective_date: date | None = None
    expiry_date: date | None = None
    renewal_due_date: date | None = None

    # The same values exactly as printed, so that a person can check them
    raw_premium: str | None = None
    raw_limit: str | None = None
    raw_deductible: str | None = None
    raw_effective_date: str | None = None
    raw_expiry_date: str | None = None
    raw_renewal_due_date: str | None = None

    # A line can need review, for example for a date, and still have a sound price.
    price_is_comparable: bool = False
    check_status: CheckStatus = CheckStatus.NEEDS_REVIEW
    check_notes: list[str] = Field(default_factory=list)
