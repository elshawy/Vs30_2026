"""
Small helpers for readable progress logging.
"""


def format_duration(seconds):
    """
    Format a duration in seconds as e.g. '3.43s', '2m 05s' or '1h 02m'.
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, sec = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m {sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"
