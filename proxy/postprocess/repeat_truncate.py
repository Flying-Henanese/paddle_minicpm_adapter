"""Repetition detection from sdk/minicpmvocr/postprocess/markdown.py."""

from collections import Counter


def _prefix_matches(text: str) -> list[int]:
    """Return the length of the prefix match at each offset (the Z array)."""
    size = len(text)
    matches = [0] * size
    left = right = 0
    for offset in range(1, size):
        length = min(right - offset, matches[offset - left]) if offset < right else 0
        while offset + length < size and text[length] == text[offset + length]:
            length += 1
        matches[offset] = length
        if offset + length > right:
            left, right = offset, offset + length
    return matches


def truncate_repetitive_content(content: str, min_count: int = 50) -> str:
    if not content or len(content) < min_count:
        return content
    stripped = content.strip()
    if not stripped:
        return content

    size = len(stripped)
    if "\n" not in stripped:
        if size > 100:
            suffix_matches = _prefix_matches(stripped[::-1])
            for unit_len in range(8, size // 5 + 1):
                count = 1 + suffix_matches[unit_len] // unit_len
                repeated = count * unit_len
                if count >= 5 and repeated * 2 > size:
                    return stripped[:size - repeated]

        if size > 10:
            prefix_matches = _prefix_matches(stripped)
            # Compare only complete units. A leftover suffix never affects this rule.
            for unit_len in range(1, size // 10 + 1):
                count = size // unit_len
                if prefix_matches[unit_len] >= (count - 1) * unit_len:
                    return stripped[:unit_len]
        return content

    lines = [line.strip() for line in stripped.split("\n") if line.strip()]
    if len(lines) >= 10:
        most_common, count = Counter(lines).most_common(1)[0]
        if count >= 10 and count / len(lines) >= 0.8:
            return most_common
    return content
