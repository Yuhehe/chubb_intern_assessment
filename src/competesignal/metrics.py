"""Figures with an id. The LLM that writes the conclusions only refers to them by id."""

from dataclasses import dataclass, field

from pydantic import BaseModel


class Metric(BaseModel):
    id: str
    description: str
    value: float | str
    text: str  # The value as shown to a reader


@dataclass
class Metrics:
    items: list[Metric] = field(default_factory=list)

    def add(self, id: str, description: str, value: float | str | None, text: str) -> None:
        if value is not None:
            self.items.append(Metric(id=id, description=description, value=value, text=text))

    def count(self, id: str, description: str, value: int) -> None:
        self.add(id, description, int(value), f"{int(value):,}")

    def percent(self, id: str, description: str, value: float | None) -> None:
        self.add(id, description, value, "" if value is None else f"{value:.1%}")

    def money(self, id: str, description: str, value: float, currency: str) -> None:
        self.add(id, description, value, f"{currency} {value:,.0f}")


def difference(gap: float) -> str:
    return f"{abs(gap):.1%} {'dearer' if gap > 0 else 'cheaper'}"


def slug(name: str) -> str:
    return "_".join("".join(c if c.isalnum() else " " for c in name.lower()).split())
