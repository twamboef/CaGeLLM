"""
SQL Injection Detector (based on libinjection)
----------------------------------------------
Drop-in string-based SQL injection detection.
Requires: pip install pylibinjection
"""

import pylibinjection
import libinjection

def is_sql_injection(text: str) -> bool:
    """
    Returns True if libinjection believes this string is SQL injection.
    """
    if not text or not isinstance(text, str):
        return False
    # return bool(pylibinjection.detect_sqli(bytes(text, encoding="utf-8")))
    return bool(libinjection.is_sql_injection(text)['is_sqli'])


# def explain_sql_injection(text: str):
#     """
#     Returns a dict with details from libinjection
#     (fingerprint and whether it was identified as SQLi).
#     """
#     if not text:
#         return {"is_sqli": False, "fingerprint": None}
#
#     result = pylibinjection.sqli(text)
#     # result returns (is_sqli_bool, fingerprint_str)
#     return {
#         "is_sqli": result[0],
#         "fingerprint": result[1],
#     }


def is_rce(text: str) -> bool:
    return is_sql_injection(text)