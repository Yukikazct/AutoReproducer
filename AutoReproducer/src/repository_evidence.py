"""Find GitHub repositories in document text without treating links as official.

The evidence records are deliberately plain dictionaries so they can travel
through the existing agent, progress, and audit JSON boundaries.
"""
import re
from urllib.parse import urlsplit


REPOSITORY_EVIDENCE_API_VERSION = 1


_REPOSITORY_LINK = re.compile(
    r"(?<![\w.@/-])(?:https?://)?(?:www\.)?github\.com/"
    r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
    r"(?:/[^\s<>\"'\)\]\}]+)?(?:[?#][^\s<>\"'\)\]\}]+)?", re.I)
_NUMBERED_REPOSITORY_LINK = re.compile(
    r"(?m)^[ \t]*(?P<number>\d{1,3})[ \t]*(?P<url>"
    + _REPOSITORY_LINK.pattern.removeprefix(r"(?<![\w.@/-])") + r")", re.I)
_REFERENCES = re.compile(r"(?im)^\s*(?:\d+\.?\s+)?(?:references|bibliography)\s*$")
_APPENDIX = re.compile(r"(?im)^\s*(?:appendix|supplementary material)\b")


def _declaration_pattern(pattern):
    """Permit PDF word hyphenation only inside declaration vocabulary.

    Match the original text, including its original offsets. Context snippets
    collapse line breaks to spaces, so both ``avail-\nable`` and ``avail- able``
    must retain the same classification. URL repair keeps repository hyphens.
    """
    vocabulary = ("source code our implementation software library available publicly freely openly "
                  "published released provided found downloaded accessed release provide publish authors "
                  "prior previous baseline").split()
    words = re.compile(r"\b(?:" + "|".join(vocabulary) + r")\b")
    return words.sub(lambda match: r"(?:-\s+|\u00ad\s*)?".join(match.group()), pattern)


_AUTHOR_CODE = re.compile(_declaration_pattern(
    r"(?<![\w])(?:\d{1,3})?(?:source\s+code(?:s)?|our\s+(?:code(?:s)?(?:\s+and\s+data)?|implementation(?:s)?|software|library)|"
    r"(?:code(?:s)?|implementation(?:s)?|software|library)(?:\s+for\s+[^.!?]{1,80})?)"
    r"\s+(?:(?:is|are|was|has\s+been|can\s+be|will\s+be)\s+)?"
    r"(?:publicly\s+|freely\s+|openly\s+)?(?:available|published|released|provided|found|downloaded|accessed)\b"
    r"|\b(?:we|the\s+authors)\s+(?:also\s+)?(?:release|provide|publish|open[- ]source)\b"
    r"[^.!?]{0,100}\b(?:code(?:s)?|implementation(?:s)?|software|library)\b"
    # Footnote extraction can join the marker directly to "Code". A labelled
    # code-for-project link is an explicit declaration even without "available".
    r"|(?<![\w])(?:\d{1,3})?(?:source\s+code|code|implementation|software|library)"
    r"\s+for\s+[^.!?:]{1,140}:\s*(?=(?:https?://)?(?:www\.)?github\b)"
    # Abstracts also use a direct source label rather than a finite verb.
    # Require its immediate repository target, not an arbitrary nearby link.
    r"|(?<![\w])(?:\d{1,3})?(?:source\s+code|our\s+(?:code|implementation|software|library))"
    r"\s+(?:at|on)\s*:?[ \t\r\n]*(?=(?:https?://)?(?:www\.)?github\.com/)"), re.I)
_EXTERNAL_CODE = re.compile(_declaration_pattern(
    r"\b(?:third(?:-\s*|\s+)party|prior\s+work|previous\s+work|baseline\s+(?:source\s+)?(?:code|implementation)(?:s)?)\b"
    r"|\b(?:code|implementation)(?:s)?\s+for\s+(?:the\s+)?baseline\b"), re.I)
_NON_REPOSITORY_OWNERS = {
    "about", "collections", "contact", "enterprise", "events", "explore",
    "features", "issues", "join", "login", "marketplace", "new", "notifications",
    "orgs", "organizations", "pricing", "pulls", "search", "settings", "sponsors",
    "topics", "trending",
}


def _repair_url_wraps(text):
    """Repair only URL syntax boundaries, preserving unrelated prose spacing.

    Arbitrary whitespace is not deleted: a repository at the end of a line must
    not absorb the first word of the next sentence. A broken host or a wrap after
    a slash/hyphen is unambiguous enough to repair.
    """
    text = str(text or "")
    # A position map keeps contexts and raw URLs tied to the original text.
    chars, positions = [], []
    for index, char in enumerate(text):
        if char in ("\u00ad", "\u200b"):
            continue
        chars.append(char)
        positions.append(index)
    pattern = re.compile(
        r"(?<=[/-])[ \t]*\r?\n[ \t]*(?=[A-Za-z0-9_-])|"
        r"(?<=github\.)[ \t]*\r?\n[ \t]*(?=com/)|"
        r"(?<=github)[ \t]*\r?\n[ \t]*(?=\.com/)", re.I)
    # Limit repairs to a URL token (including a not-yet-complete github host).
    cursor = 0
    while True:
        repaired = "".join(chars)
        match = pattern.search(repaired, cursor)
        if match is None:
            break
        prefix = repaired[max(0, match.start() - 240):match.start()]
        token = re.split(r"[\s<>\"'\)\]\}]", prefix)[-1]
        if re.search(r"(?:https?://)?(?:www\.)?github(?:\.|\.com/)", token, re.I):
            del chars[match.start():match.end()]
            del positions[match.start():match.end()]
            cursor = match.start()
        else:
            cursor = match.end()
    return "".join(chars), positions


def normalize_repository_url(raw_url):
    """Return a GitHub repository root, accepting PDF line wraps and bare hosts."""
    if not isinstance(raw_url, str):
        return ""
    candidate = re.sub(r"\s+", "", raw_url.replace("\u00ad", "").replace("\u200b", ""))
    candidate = candidate.strip("<>[](){}\"',.;:!?")
    if re.match(r"^(?:www\.)?github\.com/", candidate, re.I):
        candidate = "https://" + candidate
    try:
        parts = urlsplit(candidate)
        if (parts.scheme.lower() not in ("http", "https") or
                (parts.hostname or "").lower() not in ("github.com", "www.github.com") or
                parts.username or parts.password or parts.port):
            return ""
    except ValueError:
        return ""
    path = parts.path.strip("/").split("/")
    if len(path) < 2:
        return ""
    owner, repository = path[:2]
    repository = repository.rstrip(".,;:!?")
    if repository.lower().endswith(".git"):
        repository = repository[:-4]
    if (owner.lower() in _NON_REPOSITORY_OWNERS or owner in (".", "..") or
            repository in ("", ".", "..") or
            not re.fullmatch(r"[A-Za-z0-9_.-]+", owner) or
            not re.fullmatch(r"[A-Za-z0-9_.-]+", repository)):
        return ""
    return f"https://github.com/{owner}/{repository}"


def _context(text, start, end):
    value = text[max(0, start - 280):min(len(text), end + 160)]
    value = re.sub(r"[\x00-\x08\x0e-\x1f]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def is_author_code_statement(context):
    """Recognize an explicit code declaration without claiming official ownership."""
    return bool(isinstance(context, str) and _AUTHOR_CODE.search(context)
                and not _EXTERNAL_CODE.search(context))


def _evidence(url, raw_url, page, source, context, reference=False, claim_context=None):
    claim = context if claim_context is None else claim_context
    author_code = bool(not reference and is_author_code_statement(claim))
    return {"url": url, "raw_url": raw_url, "page": page, "source": source,
            "context": context, "evidence_type": "reference" if reference else (
                "author_code_statement" if author_code else "repository_link"),
            "is_author_code": author_code}


def _numbered_annotation_claim(page_text, url, page_annotations, headings, initial_reference):
    """Join explicit code declarations to unique same-page numbered URI footnotes.

    PDF text can glue the footnote number and following column prose to a URL.
    The annotation supplies the canonical target; the shared number supplies the
    relationship to the declaration. Neither proximity nor a URL prefix alone
    is sufficient to establish authorship.
    """
    repaired, positions = _repair_url_wraps(page_text)

    def reference_at(offset):
        state = initial_reference
        for heading_offset, heading_state in headings:
            if heading_offset <= offset:
                state = heading_state
        return state

    targets, footnotes = {}, {}
    for annotation in page_annotations:
        target = normalize_repository_url(annotation.get("raw_url", ""))
        if not target:
            continue
        visible = re.escape(target.removeprefix("https://"))
        pattern = re.compile(r"(?<![\w])(?P<number>\d{1,3})[ \t]*"
                             r"(?:https?://)?" + visible, re.I)
        for match in pattern.finditer(repaired):
            offset = positions[match.start()]
            if reference_at(offset):
                continue
            number = match.group("number")
            targets.setdefault(number, set()).add(target.lower())
            footnotes.setdefault((number, target.lower()), []).append(
                page_text[offset:positions[match.end() - 1] + 1])

    claims = []
    for declaration in _AUTHOR_CODE.finditer(page_text):
        if reference_at(declaration.start()):
            continue
        # A numbered declaration is a short sentence, not arbitrary page text.
        tail = page_text[declaration.end():declaration.end() + 200]
        marker = re.match(r"[^.!?]{0,160}?\b(?:github|here|online|at|on)\s*\.?[ \t]*"
                          r"(?:\[\s*)?(\d{1,3})(?:\s*\])?"
                          r"(?=\s*[.,;:]|[ \t]*(?:\r?\n|$))",
                          tail, re.I)
        if not marker:
            continue
        number = marker.group(1)
        if targets.get(number) != {url.lower()}:
            continue
        start = max(0, declaration.start() - 100)
        # Preserve preceding baseline/third-party qualifiers in this sentence.
        prefix = page_text[start:declaration.start()]
        boundary = max(prefix.rfind("."), prefix.rfind("!"), prefix.rfind("?"))
        start += boundary + 1
        claim = page_text[start:declaration.end() + marker.end()].strip()
        if is_author_code_statement(claim):
            claims.append(claim)
    if len(claims) != 1:
        return ""
    number_targets = [number for number, values in targets.items() if values == {url.lower()}]
    footnote_text = " ".join(value for number in number_targets
                             for value in footnotes.get((number, url.lower()), []))
    return re.sub(r"\s+", " ", claims[0] + " " + footnote_text).strip()


def extract_repository_links(pages, annotations=()):
    """Extract ranked repository evidence from all pages and URI annotations.

    ``annotations`` entries contain 1-based ``page``, ``raw_url``, and optional
    nearby visible ``context``. Duplicate annotation rectangles for one wrapped
    link are collapsed, while text and annotation provenance remain independent.
    """
    annotations = tuple(annotations)
    records, page_reference, page_headings = [], {}, {}
    reference_section = False
    for page_number, text in enumerate(pages, 1):
        text = str(text or "")
        page_reference[page_number] = reference_section
        headings = sorted([(m.start(), True) for m in _REFERENCES.finditer(text)] +
                          [(m.start(), False) for m in _APPENDIX.finditer(text)])
        page_headings[page_number] = headings
        repaired, positions = _repair_url_wraps(text)
        matches = [(match.start(), match.end(), match.group(), False)
                   for match in _REPOSITORY_LINK.finditer(repaired)]
        numbered = [(match.start("url"), match.end("url"), match.group("url"), True)
                    for match in _NUMBERED_REPOSITORY_LINK.finditer(repaired)]
        numbered = [item for item in numbered if item[:2] not in {value[:2] for value in matches}]
        matches = sorted(matches + numbered)
        page_annotations = [item for item in annotations if item.get("page") == page_number]
        canonical = {normalize_repository_url(item.get("raw_url", "")) for item in page_annotations}
        numbered_annotations = []
        urls = []
        for match_start, match_end, raw_url, is_numbered in matches:
            url = normalize_repository_url(raw_url)
            if is_numbered:
                # A real annotation can disambiguate column prose glued to the
                # visible URL. Without one, retain only the literal text target.
                candidates = [target for target in canonical if target and
                              raw_url.lower().startswith(target.lower())]
                if len(candidates) == 1:
                    url = candidates[0]
                if url:
                    numbered_annotations.append({"page": page_number, "raw_url": url})
            urls.append(url)
        for index, (match_start, match_end, raw_url, is_numbered) in enumerate(matches):
            url = urls[index]
            if not url:
                continue
            start, end = positions[match_start], positions[match_end - 1] + 1
            reference = reference_section
            for offset, state in headings:
                if offset <= start:
                    reference = state
            # A declaration for a previous link must not be inherited merely
            # because a different repository appears in the same paragraph.
            left = positions[matches[index - 1][1] - 1] + 1 if index else 0
            right = positions[matches[index + 1][0]] if index + 1 < len(matches) else len(text)
            context = _context(text[max(left, start - 280):min(right, end + 160)],
                               start - max(left, start - 280), end - max(left, start - 280))
            record = _evidence(url, text[start:end], page_number, "pdf_text", context, reference,
                               text[max(left, start - 280):end])
            if is_numbered and not record["is_author_code"] and not reference:
                claim = _numbered_annotation_claim(text, url, page_annotations + numbered_annotations,
                                                   headings, page_reference[page_number])
                if claim:
                    record.update(context=claim, evidence_type="author_code_statement", is_author_code=True)
            records.append(record)
        if headings:
            reference_section = headings[-1][1]

    text_records = list(records)
    for annotation in annotations:
        raw_url = annotation.get("raw_url", "")
        url = normalize_repository_url(raw_url)
        page = annotation.get("page")
        if not url or not isinstance(page, int) or not 1 <= page <= len(pages):
            continue
        matching = next((record for record in text_records
                         if record["page"] == page and record["url"].lower() == url.lower()), None)
        context = (matching["context"] if matching else
                   re.sub(r"\s+", " ", str(annotation.get("context", ""))).strip())
        reference = page_reference.get(page, False)
        if matching:
            reference = matching["evidence_type"] == "reference"
        else:
            page_text = str(pages[page - 1] or "")
            collapsed = re.sub(r"\s+", " ", page_text).strip()
            offset = collapsed.find(context) if context else -1
            if offset >= 0:
                declaration = _AUTHOR_CODE.search(context)
                # Nearby annotation context can begin above a References
                # heading. Classify the declaration itself, not its first line.
                offset += declaration.start() if declaration else max(0, len(context) - 1)
            for heading_offset, state in page_headings[page]:
                # Use the nearby visible text to locate a URI within its page.
                # If that position is unavailable, a references page remains a
                # conservative reference candidate instead of an author claim.
                if offset < 0 or len(re.sub(r"\s+", " ", page_text[:heading_offset]).strip()) <= offset:
                    reference = state
        record = _evidence(url, raw_url, page, "pdf_annotation", context, reference)
        if matching:
            record["evidence_type"] = matching["evidence_type"]
            record["is_author_code"] = matching["is_author_code"]
        if not record["is_author_code"] and not reference:
            claim = _numbered_annotation_claim(
                str(pages[page - 1] or ""), url,
                [item for item in annotations if item.get("page") == page],
                page_headings[page], page_reference[page])
            if claim:
                record.update(context=claim, evidence_type="author_code_statement", is_author_code=True)
        records.append(record)

    unique = []
    preferred_annotations = set()
    seen = set()
    for record in records:
        # An underscore URL wrap may look like a complete (but nonexistent)
        # repository to the text parser. Prefer the actual same-page URI only
        # when the visible continuation confirms its exact remaining name.
        # Keep genuinely different prefix repositories and ambiguous targets.
        if record['source'] == 'pdf_text':
            candidates = [candidate for candidate in records
                         if candidate['source'] == 'pdf_annotation'
                         and candidate['page'] == record['page']
                         and candidate['evidence_type'] == record['evidence_type']
                         and candidate['url'].lower().startswith(record['url'].lower())
                         and len(candidate['url']) > len(record['url'])]
            confirmed = {candidate['url'].lower() for candidate in candidates
                         if re.search(re.escape(record['raw_url']) + r'\s+'
                                       + re.escape(candidate['url'][len(record['url']):])
                                       + r'(?=[\s.,;:!?]|$)', record['context'], re.I)}
            if len(confirmed) == 1:
                if record['url'].endswith('_'):
                    continue
                # Kerning extraction can insert a space inside an ordinary
                # repository word. Prefer its unique, visibly confirmed URI,
                # retaining the literal text candidate and its provenance.
                if record['is_author_code'] and len({item['url'].lower() for item in candidates}) == 1:
                    preferred_annotations.add((record['page'], next(iter(confirmed))))
        key = (record["url"].lower(), record["page"], record["source"],
               record["raw_url"], record["context"])
        if key not in seen:
            unique.append(record)
            seen.add(key)
    ranks = {"author_code_statement": 0, "repository_link": 1, "reference": 2}
    return sorted(unique, key=lambda record: (ranks[record["evidence_type"]], record["page"],
        0 if record['source'] == 'pdf_annotation' and
        (record['page'], record['url'].lower()) in preferred_annotations else 1))
