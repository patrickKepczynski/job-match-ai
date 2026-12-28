import pytest

from pii import mask_pii


@pytest.mark.parametrize("raw, expected", [
    ("anna.berg@mail.se", "[EMAIL]"),
    ("070-123 45 67", "[PHONE]"),
    ("+46 (0)70-123 45 67", "[PHONE]"),
    ("070\u2011123 45 67", "[PHONE]"),
    ("19900101-1234", "[PNR]"),
    ("900101-1234", "[PNR]"),
    ("linkedin.com/in/anna-berg", "[LINK]"),
    ("https://www.GitHub.com/annaberg", "[LINK]"),
    ("2020-2022", "2020-2022"),
    ("2019 - 2023", "2019 - 2023"),
    ("411 01 Göteborg", "411 01 Göteborg"),
    ("Namn: Anna Andersson\nOrt: Malmö", "Namn: [NAME]\nOrt: Malmö"),
    ("Adress: Exempelgatan 1\nTelefon: 070-123 45 67", "Adress: [ADDRESS]\nTelefon: [PHONE]"),
])
def test_mask_pii(raw, expected):
    assert mask_pii(raw) == expected
