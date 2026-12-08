import re


def normalize_social_text(text: str) -> str:
    """Strips URLs, collapses repeated characters, and normalizes whitespace."""
    cleaned = re.sub(r"https?://\S+", " <URL> ", text)
    cleaned = re.sub(r"(.)\1{2,}", r"\1\1", cleaned)
    return " ".join(cleaned.split()).strip()
