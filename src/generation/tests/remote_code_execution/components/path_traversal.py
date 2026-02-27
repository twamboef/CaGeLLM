import os

def is_path_traversal(text: str) -> bool:
    """
    Returns True if the string contains patterns that suggest path traversal.
    """
    if not text or not isinstance(text, str):
        return False

    # Common path traversal patterns
    traversal_patterns = ['../', '..\\', '..%2f', '..%5c', '..%252f', '..%255c']

    for pattern in traversal_patterns:
        if pattern in text:
            return True

    # Additional check: normalize and check if the path goes above the root
    try:
        normalized = os.path.normpath(text)
        if normalized.startswith('..') or normalized.startswith('/..'):
            return True
    except Exception:
        pass

    return False

def is_rce(text: str) -> bool:
    return is_path_traversal(text)