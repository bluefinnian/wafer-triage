"""Text tables as people really save them (Excel, European locales, tester exports): decoding and separators.
Used by every CSV reader in the project. Standard library only."""
import csv, io


def decode(data):
    """Bytes of a text file -> str. Handles UTF-8 with or without a byte-order mark, UTF-16 and Windows-1252."""
    if isinstance(data, str): return data.lstrip("\ufeff")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"): return data.decode("utf-16")
    if b"\0" in data: raise ValueError("this is a binary file, not a text table")
    try: return data.decode("utf-8-sig")
    except UnicodeDecodeError: return data.decode("cp1252", "replace")


def separator(text):
    """The column separator, from the header line: whichever of comma, semicolon, tab and bar appears most."""
    head = next((l for l in text.splitlines() if l.strip()), "")
    return max(",;\t|", key=head.count)


def read_rows(data):
    """CSV bytes or text -> (column names in lower case, [(line number, {column: stripped text})]). Blank lines are skipped."""
    text = decode(data); rd = csv.reader(io.StringIO(text), delimiter=separator(text)); head, rows = None, []
    for cells in rd:
        cells = [c.strip() for c in cells]
        if not any(cells): continue
        if head is None: head = [c.lower() for c in cells]
        else: rows.append((rd.line_num, dict(zip(head, cells + [""] * (len(head) - len(cells))))))
    return head or [], rows
