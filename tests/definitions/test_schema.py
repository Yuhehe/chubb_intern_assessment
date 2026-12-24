import pytest
from pydantic import ValidationError

from competesignal.definitions.schema import CheckStatus, CompetitorLine, TaxBasis

BASE = {
    "source_file": "hk/a.txt",
    "line_no": 1,
    "doc_type": "single_quote",
    "extraction_method": "text",
    "model": "m",
    "product_line": "Burglary",
}


def test_unstated_fields_stay_empty_and_unreviewed():
    line = CompetitorLine(**BASE)
    assert line.renewal_due_date is None and line.premium is None
    assert line.tax_basis is TaxBasis.NOT_STATED
    assert line.check_status is CheckStatus.NEEDS_REVIEW


@pytest.mark.parametrize("bad", [{"product_line": "Cyber"}, {"premium": 0}, {"premum": 5}])
def test_wrong_values_are_rejected(bad):
    with pytest.raises(ValidationError):
        CompetitorLine(**{**BASE, **bad})
