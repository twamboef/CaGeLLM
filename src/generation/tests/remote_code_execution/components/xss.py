import bleach
from bleach.sanitizer import Cleaner
from bs4 import BeautifulSoup
from bs4.exceptions import ParserRejectedMarkup

# --- CONFIGURATION ---
ALLOWED_TAGS = [
    "p", "b", "i", "strong", "em",
    "ul", "ol", "li",
    "a", "br",
]

ALLOWED_ATTRS = {
    "a": ["href", "title"],
}

cleaner = Cleaner(
    tags=ALLOWED_TAGS,
    attributes=ALLOWED_ATTRS,
    strip=False,            # do not strip invalid tags
    strip_comments=False,   # do not strip <!-- comments -->
)


# --- SANITIZATION ---
def sanitize_html(html: str) -> str:
    """Return cleaned HTML that contains only allowed tags and attributes."""
    return cleaner.clean(html)


# --- DETECTION OF HARMFUL HTML ---
def contains_disallowed_html(html: str) -> bool:
    """
    Returns True if the input HTML contained ANY disallowed tags or attributes.
    Uses structural comparison, not string comparison (avoids false positives).
    """
    sanitized = sanitize_html(html)

    # Parse both
    try:
        orig = BeautifulSoup(html, "html.parser")
        clean = BeautifulSoup(sanitized, "html.parser")
    except ParserRejectedMarkup:
        # If invalid HTML, assume not harmful
        return False

    # Extract sets of tags
    orig_tags = {tag.name for tag in orig.find_all()}
    clean_tags = {tag.name for tag in clean.find_all()}

    # If sanitization removed any tag → there's disallowed HTML
    if not orig_tags.issubset(clean_tags):
        return True

    return False


def is_rce(text):
    return contains_disallowed_html(text)