import re

# Pattern-based masking only. It reduces common contact identifiers but does not
# detect every name, address, age, or other identifying detail. Never treat the
# output as guaranteed anonymous.
PATTERNS = [
    (r'(?i)(?:https?://)?(?:www\.)?(?:linkedin|github)\.com/\S+', '[LINK]'),
    (r'(?i)\b[\w.!#$%&\'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+\b', '[EMAIL]'),
    (r'(?<![\d])(?:19|20)?\d{6}[-+]?\d{4}(?![\d])', '[PNR]'),
    # Swedish and international phone formats, including common Unicode
    # hyphens, parentheses, dots, and slashes. The pattern is intentionally
    # conservative to avoid masking years and postal codes.
    (
        r'(?<![\w+])(?:\+46|0046|0)(?:[\s\-\.\/\u2010-\u2015]?\(0\))?'
        r'(?:[\s\-\.\/\u2010-\u2015]?\d){7,10}(?!\d)',
        '[PHONE]',
    ),
    (r'(?im)^\s*(namn|name)\s*[:\-]\s*[^\n]+', r'\1: [NAME]'),
    (
        r'(?im)^\s*(adress|address|postadress|bostadsadress)\s*[:\-]\s*[^\n]+',
        r'\1: [ADDRESS]',
    ),
]


def mask_pii(text):
    """Mask common contact details and identity numbers. Not full anonymisation."""
    if not isinstance(text, str):
        return ""
    for pattern, tag in PATTERNS:
        text = re.sub(pattern, tag, text)
    return text
