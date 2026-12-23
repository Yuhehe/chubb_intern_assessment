"""Our five product lines and what each one covers.

The definitions are given to the LLM so that it classifies by what is covered,
not by the exact words a competitor uses.
"""

from dataclasses import dataclass
from enum import StrEnum


class ProductLine(StrEnum):
    PROPERTY_FIRE = "Property / Fire"
    WORKMENS_COMPENSATION = "Workmen's Compensation"
    PUBLIC_LIABILITY = "Public Liability"
    BUSINESS_INTERRUPTION = "Business Interruption"
    BURGLARY = "Burglary"
    # Anything we do not sell. Always sent for human review, never forced into a line above.
    OTHER = "Other"


OUR_PRODUCT_LINES = tuple(line for line in ProductLine if line is not ProductLine.OTHER)


@dataclass(frozen=True)
class Definition:
    covers: str  # Same wording as `coverage_description` in our master data.
    excludes: str
    easily_confused_with: str


DEFINITIONS: dict[ProductLine, Definition] = {
    ProductLine.PROPERTY_FIRE: Definition(
        covers="Buildings, contents and stock against fire and allied perils",
        excludes="Theft after a break-in, lost profit, and injury to people",
        easily_confused_with=(
            "Business Interruption, which pays for profit lost after the damage, "
            "not for the damage itself"
        ),
    ),
    ProductLine.WORKMENS_COMPENSATION: Definition(
        covers="Statutory compensation for injury to employees arising from employment",
        excludes="Injury to customers, visitors or other third parties",
        easily_confused_with="Public Liability, which covers people who are not employees",
    ),
    ProductLine.PUBLIC_LIABILITY: Definition(
        covers="Legal liability to third parties for bodily injury or property damage",
        excludes="Injury to the insured's own employees and damage to the insured's own property",
        easily_confused_with="Workmen's Compensation, which covers the insured's own employees",
    ),
    ProductLine.BUSINESS_INTERRUPTION: Definition(
        covers="Loss of gross profit following an insured property damage event",
        excludes="The cost of repairing or replacing the damaged property",
        easily_confused_with="Property / Fire, which pays for the damaged property itself",
    ),
    ProductLine.BURGLARY: Definition(
        covers="Loss of contents or stock due to forcible and violent entry",
        excludes="Loss caused by fire, and damage that involves no break-in",
        easily_confused_with="Property / Fire, which covers the same items against other causes",
    ),
}


def definitions_prompt() -> str:
    """The definitions as text for an LLM prompt."""
    lines = []
    for line, definition in DEFINITIONS.items():
        lines.append(
            f"- {line.value}\n"
            f"  Covers: {definition.covers}.\n"
            f"  Does not cover: {definition.excludes}.\n"
            f"  Easily confused with: {definition.easily_confused_with}."
        )
    lines.append(f"- {ProductLine.OTHER.value}\n  Any cover that fits none of the lines above.")
    return "\n".join(lines)
