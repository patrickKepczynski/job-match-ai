import re

PATTERNS = [
    (r'(?i)(?:https?://)?(?:www\.)?(?:linkedin|github)\.com/\S+', '[LINK]'),
    (r'\S+@\S+\.\S+', '[EMAIL]'),
    (r'(?<!\d)(?:19|20)?\d{6}[-+]?\d{4}(?!\d)', '[PNR]'),
    (r'(?<![\w+])(?:\+46|0046|0)(?:[ \-]?\(0\))?(?:[ \-]?\d){7,10}(?!\d)', '[PHONE]'),
]


def mask_pii(text):
    """Mask common contact details and identity numbers. Not full anonymisation."""
    for pattern, tag in PATTERNS:
        text = re.sub(pattern, tag, text)
    return text
