"""Masks personal data in text that must be kept (M5.4): redact_pii.

RAGOps keeps questions out of logs and traces (only a hash and a length). For debugging, the
trace_masked_questions setting adds the question with personal data masked: emails, phone
numbers, US Social Security numbers, payment card numbers (checked with the Luhn sum, so an
ordinary long number stays) and IP addresses. Masking is a safety net, not anonymization:
names and free-text secrets pass through, so the setting stays off in production.
"""

import re

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
# An optional country code, then 3-3-4 digits: (415) 555-0199, +1 415 555 0199, 415.555.0199.
_PHONE = re.compile(r"(?<![\w-])(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")


# True when the digits pass the Luhn check that payment card numbers carry.
def _luhn_valid(digits: str) -> bool:
    total = 0
    for position, character in enumerate(reversed(digits)):
        digit = int(character)
        if position % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _mask_card(match: re.Match) -> str:
    digits = re.sub(r"\D", "", match.group())
    return "[CARD]" if _luhn_valid(digits) else match.group()


# The text with emails, SSNs, card numbers, IP addresses and phone numbers replaced by
# [EMAIL], [SSN], [CARD], [IP] and [PHONE]. Order matters: cards before phones, so a card's
# digits are not read as a phone number.
def redact_pii(text: str) -> str:
    text = _EMAIL.sub("[EMAIL]", text)
    text = _SSN.sub("[SSN]", text)
    text = _CARD.sub(_mask_card, text)
    text = _IPV4.sub("[IP]", text)
    text = _PHONE.sub("[PHONE]", text)
    return text
