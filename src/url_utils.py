"""URL normalization, filtering, trap avoidance, and Boğaziçi organizational classification."""

from __future__ import annotations

import posixpath
import re
from typing import Iterable, Sequence
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

# Non-HTML file extensions to skip before making HTTP requests.
EXCLUDED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".ods", ".odp",
        ".rtf", ".csv", ".tsv", ".xml", ".rss", ".atom", ".json", ".yaml", ".yml",
        ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".bmp", ".tif", ".tiff", ".heic",
        ".mp4", ".m4v", ".avi", ".mov", ".wmv", ".mkv", ".webm", ".flv", ".mpeg", ".mpg",
        ".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a",
        ".zip", ".rar", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z",
        ".css", ".js", ".mjs", ".map", ".woff", ".woff2", ".ttf", ".otf", ".eot",
        ".exe", ".dmg", ".pkg", ".deb", ".rpm", ".apk", ".iso", ".bin", ".msi",
        ".ps", ".eps", ".bib", ".tex", ".cls", ".sty", ".ics", ".vcf",
    }
)

# Tracking and ephemeral query parameters to remove during normalization.
TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id",
        "fbclid", "gclid", "dclid", "msclkid", "yclid", "twclid", "igshid",
        "mc_cid", "mc_eid", "_ga", "_gl", "_hsenc", "_hsmi", "ref", "referrer",
        "source", "share", "si", "spm", "s_kwcid", "trk", "vero_id",
    }
)

# Query parameter keys indicative of search/filter/calendar traps.
TRAP_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "s", "search", "q", "query", "keyword", "keywords", "searchword",
        "filter", "sort", "orderby", "order", "dir", "direction",
        "print", "replytocom", "share", "action", "do", "rev", "diff", "oldid",
        "ical", "outlook-ical", "tribe-bar-date", "eventdate", "date", "month", "year", "day",
        "format", "download", "attachment", "export", "redirect", "returnurl", "next",
    }
)

PAGINATION_QUERY_KEYS: frozenset[str] = frozenset(
    {"page", "paged", "p", "pg", "offset", "start", "sf_paged"}
)

LOGIN_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/(login|signin|sign-in|logout|signout|auth|oauth|sso|cas|shibboleth)(/|$)", re.I),
    re.compile(r"/(wp-login|wp-admin|admin|user/login|account/login|giris|oturum|kullanici-girisi|dogrulama)(/|$|\.)", re.I),
)

CALENDAR_DATE_PATH_RE = re.compile(r"/(19|20)\d{2}/(0?[1-9]|1[0-2])(/(0?[1-9]|[12]\d|3[01]))?(/|$)")
PAGINATION_PATH_RE = re.compile(r"/(page|sayfa)/(\d+)(/|$)", re.I)

# Known Boğaziçi University subdomains / prefixes -> (Organizational Unit, Category)
KNOWN_SUBDOMAIN_UNITS: dict[str, tuple[str, str]] = {
    # Central
    "root": ("Boğaziçi University Main Portal", "Central University"),
    "www": ("Boğaziçi University Main Portal", "Central University"),
    # Academic Departments
    "cmpe": ("Computer Engineering (CMPE)", "Academic Department"),
    "ee": ("Electrical & Electronics Engineering (EE)", "Academic Department"),
    "me": ("Mechanical Engineering (ME)", "Academic Department"),
    "ce": ("Civil Engineering (CE)", "Academic Department"),
    "che": ("Chemical Engineering (CHE)", "Academic Department"),
    "ie": ("Industrial Engineering (IE)", "Academic Department"),
    "math": ("Mathematics (MATH)", "Academic Department"),
    "phys": ("Physics (PHYS)", "Academic Department"),
    "chem": ("Chemistry (CHEM)", "Academic Department"),
    "bio": ("Molecular Biology & Genetics (MBG)", "Academic Department"),
    "mbg": ("Molecular Biology & Genetics (MBG)", "Academic Department"),
    "econ": ("Economics (ECON)", "Academic Department"),
    "ec": ("Economics (ECON)", "Academic Department"),
    "pols": ("Political Science & Intl Relations (POLS)", "Academic Department"),
    "soc": ("Sociology (SOC)", "Academic Department"),
    "psy": ("Psychology (PSY)", "Academic Department"),
    "hist": ("History (HIST)", "Academic Department"),
    "phil": ("Philosophy (PHIL)", "Academic Department"),
    "tkl": ("Turkish Language & Literature (TKL)", "Academic Department"),
    "wll": ("Western Languages & Literatures (WLL)", "Academic Department"),
    "westlanglit": ("Western Languages & Literatures (WLL)", "Academic Department"),
    "finearts": ("Fine Arts Unit", "Academic Department"),
    "pe": ("Physical Education & Sports (PE)", "Academic Department"),
    "turkcedersleri": ("Turkish Courses Unit", "Academic Department"),
    "ling": ("Linguistics (LING)", "Academic Department"),
    "tr": ("Translation & Interpreting Studies (TR)", "Academic Department"),
    "transint": ("Translation & Interpreting Studies (TR)", "Academic Department"),
    "mgmt": ("Management (MGMT)", "Academic Department"),
    "mis": ("Management Information Systems (MIS)", "Academic Department"),
    "int": ("International Trade (INT)", "Academic Department"),
    "trm": ("Tourism Administration (TRM)", "Academic Department"),
    "fled": ("Foreign Language Education (FLED)", "Academic Department"),
    "sced": ("Mathematics & Science Education (SCED)", "Academic Department"),
    "cet": ("Computer Education & Educational Tech (CET)", "Academic Department"),
    "ed": ("Educational Sciences (ED)", "Academic Department"),
    "pred": ("Primary Education (PRED)", "Academic Department"),
    "bme": ("Biomedical Engineering (BME)", "Academic Department"),
    "cogsci": ("Cognitive Science (COGSCI)", "Academic Department"),
    "asian": ("Asian Studies", "Academic Department"),
    "swe": ("Software Engineering (SWE)", "Academic Department"),
    "fe": ("Financial Engineering (FE)", "Academic Department"),
    "mlu": ("Modern Languages Unit (MLU)", "Academic Department"),
    # Faculties / Institutes / Schools
    "eng": ("Faculty of Engineering", "Faculty / Institute / School"),
    "muhendislik": ("Faculty of Engineering", "Faculty / Institute / School"),
    "fef": ("Faculty of Arts & Sciences", "Faculty / Institute / School"),
    "fen-edebiyat": ("Faculty of Arts & Sciences", "Faculty / Institute / School"),
    "fed": ("Faculty of Education", "Faculty / Institute / School"),
    "egitim": ("Faculty of Education", "Faculty / Institute / School"),
    "eas": ("Faculty of Economics & Admin Sciences", "Faculty / Institute / School"),
    "iibf": ("Faculty of Economics & Admin Sciences", "Faculty / Institute / School"),
    "hukuk": ("Faculty of Law", "Faculty / Institute / School"),
    "hf": ("Faculty of Law (Hukuk Fakültesi)", "Faculty / Institute / School"),
    "law": ("Faculty of Law", "Faculty / Institute / School"),
    "fen": ("Faculty of Science (Fen Fakültesi)", "Faculty / Institute / School"),
    "itbf": ("Faculty of Humanities & Social Sciences (İTBF)", "Faculty / Institute / School"),
    "esc": ("Institute of Environmental Sciences (ÇBE)", "Faculty / Institute / School"),
    "confucius": ("Confucius Institute at Boğaziçi", "Faculty / Institute / School"),
    "iletisim": ("Faculty of Communication", "Faculty / Institute / School"),
    "uygulamali": ("Faculty of Management Sciences / Applied", "Faculty / Institute / School"),
    "yadyok": ("School of Foreign Languages (YADYOK)", "Faculty / Institute / School"),
    "fbe": ("Institute for Graduate Studies in Sci & Eng (FBE)", "Faculty / Institute / School"),
    "sbe": ("Institute for Graduate Studies in Soc Sci (SBE)", "Faculty / Institute / School"),
    "ata": ("Atatürk Institute for Modern Turkish History", "Faculty / Institute / School"),
    "ies": ("Institute of Environmental Sciences", "Faculty / Institute / School"),
    "koeri": ("Kandilli Observatory & Earthquake Research Inst.", "Faculty / Institute / School"),
    "kandilli": ("Kandilli Observatory & Earthquake Research Inst.", "Faculty / Institute / School"),
    "datascience": ("Institute of Data Science & AI", "Faculty / Institute / School"),
    "dsai": ("Institute of Data Science & AI", "Faculty / Institute / School"),
    "vbi": ("Institute of Data Science & AI", "Faculty / Institute / School"),
    # Research Centers & Labs
    "arastirma": ("Office of Research (Araştırma)", "Research Center / Lab"),
    "bapproje": ("Scientific Research Projects (BAP)", "Research Center / Lab"),
    "projectoffice": ("Project Office (TTO/Projects)", "Research Center / Lab"),
    "tto": ("Technology Transfer Office (TTO)", "Research Center / Lab"),
    "lifesci": ("Center for Life Sciences & Technologies", "Research Center / Lab"),
    "tetam": ("Telecommunications & Informatics Center (TETAM)", "Research Center / Lab"),
    "iklim": ("Center for Climate Change & Policy Studies", "Research Center / Lab"),
    "climate": ("Center for Climate Change & Policy Studies", "Research Center / Lab"),
    "ceid": ("Center for Economic Design", "Research Center / Lab"),
    "caf": ("Center for Applied Finance", "Research Center / Lab"),
    "cpr": ("Center for Policy & Research", "Research Center / Lab"),
    "nazz": ("Nazım Hikmet Culture & Art Research Center", "Research Center / Lab"),
    "byzantine": ("Byzantine Studies Research Center", "Research Center / Lab"),
    "sustainability": ("Sustainability Research / Office", "Research Center / Lab"),
    "surdurulebilirlik": ("Sustainability Research / Office", "Research Center / Lab"),
    "buyem": ("Lifelong Learning Center (BÜYEM)", "Research Center / Lab"),
    "cins": ("Center for Innovation & Entrepreneurship", "Research Center / Lab"),
    "girisimcilik": ("Center for Entrepreneurship", "Research Center / Lab"),
    "enerji": ("Energy Policy Research Center", "Research Center / Lab"),
    "tamer": ("Turkish-American Research Center", "Research Center / Lab"),
    "btk": ("Center for Information Tech & Society", "Research Center / Lab"),
    "bogazicindebilim": ("Boğaziçi Science Outreach (Boğaziçi'nde Bilim)", "Research Center / Lab"),
    "fezagursey": ("Feza Gürsey Center for Physics & Math", "Research Center / Lab"),
    "buves": ("Boğaziçi Univ. Virtual Environment & Simulation", "Research Center / Lab"),
    "unsdsn": ("UN SDSN Turkey (Boğaziçi)", "Research Center / Lab"),
    "bujournal": ("Boğaziçi Journal", "Research Center / Lab"),
    "avesis": ("Academic Data System (AVESİS)", "Research Center / Lab"),
    # Library & IT
    "library": ("Boğaziçi University Library", "Library & Information Services"),
    "kutuphane": ("Boğaziçi University Library", "Library & Information Services"),
    "buarchives": ("Boğaziçi University Archives", "Library & Information Services"),
    "eduroam": ("Eduroam Wireless Network", "Library & Information Services"),
    "bilgiislem": ("Information Technology (Bilgi İşlem / CC)", "Library & Information Services"),
    "cc": ("Computer Center (CC)", "Library & Information Services"),
    "burehber": ("University Directory (BÜRehber)", "Library & Information Services"),
    "acikerisim": ("Open Access Repository", "Library & Information Services"),
    "openaccess": ("Open Access Repository", "Library & Information Services"),
    # Student & Academic Services
    "ogrenciler": ("Student Portal (Öğrenciler)", "Student & Academic Services"),
    "adaylar": ("Prospective Students (Adaylar)", "Student & Academic Services"),
    "tanitim": ("University Promotion / Admissions (Tanıtım)", "Student & Academic Services"),
    "intl": ("Office of International Relations", "Student & Academic Services"),
    "international": ("Office of International Relations", "Student & Academic Services"),
    "erasmus": ("Erasmus / Exchange Office", "Student & Academic Services"),
    "registration": ("Registrar's Office (Öğrenci İşleri)", "Student & Academic Services"),
    "oib": ("Registrar's Office (ÖİB)", "Student & Academic Services"),
    "oidb": ("Registrar's Office (ÖİDB)", "Student & Academic Services"),
    "bursofisi": ("Scholarship Office (Burs Ofisi)", "Student & Academic Services"),
    "yemekhane": ("Dining Services (Yemekhane)", "Student & Academic Services"),
    "mekik": ("Campus Shuttle Services (Mekik)", "Student & Academic Services"),
    "bucard": ("Boğaziçi Campus Card (BÜCard)", "Student & Academic Services"),
    "akademiktakvim": ("Academic Calendar", "Student & Academic Services"),
    "takvim": ("University Events Calendar", "Student & Academic Services"),
    "ogretimuyeleri": ("Faculty Members Portal", "Student & Academic Services"),
    "mediko": ("Health Center (Mediko)", "Student & Academic Services"),
    "kariyer": ("Career Center", "Student & Academic Services"),
    "kariyermerkezi": ("Career Center", "Student & Academic Services"),
    "career": ("Career Center", "Student & Academic Services"),
    "advising": ("Academic Advising Office", "Student & Academic Services"),
    "getem": ("GETEM (Assistive Tech & Education Lab)", "Student & Academic Services"),
    "ia": ("International Affairs", "Student & Academic Services"),
    "yurtlar": ("Dormitories Office", "Student & Academic Services"),
    "burs": ("Scholarship Office", "Student & Academic Services"),
    "deanofstudents": ("Dean of Students", "Student & Academic Services"),
    "ogrencidekanligi": ("Dean of Students", "Student & Academic Services"),
    "engelsiz": ("Disability Support Office", "Student & Academic Services"),
    "summer": ("Summer Term Office", "Student & Academic Services"),
    "yazokulu": ("Summer Term Office", "Student & Academic Services"),
    "burem": ("Psychological Counseling Center (BÜREM)", "Student & Academic Services"),
    "yabanciogrenci": ("International Admissions", "Student & Academic Services"),
    # News, Media & Campus Life
    "haberler": ("Boğaziçi News (Haberler)", "News, Media & Campus Life"),
    "news": ("Boğaziçi News", "News, Media & Campus Life"),
    "bulive": ("BÜLive Media Portal", "News, Media & Campus Life"),
    "bucampus": ("BÜCampus Portal", "News, Media & Campus Life"),
    "mezun": ("Alumni Office", "News, Media & Campus Life"),
    "alumni": ("Alumni Office", "News, Media & Campus Life"),
    "spor": ("Sports Coordination / Athletics", "News, Media & Campus Life"),
    "sporsube": ("Sports Office (Spor Şube)", "News, Media & Campus Life"),
    "sanaltur": ("Virtual Campus Tour (Sanal Tur)", "News, Media & Campus Life"),
    "harita": ("Campus Map (Harita)", "News, Media & Campus Life"),
    "buplus": ("BU+ Culture & Arts Commission", "News, Media & Campus Life"),
    "filmmedia": ("Film & Media Center", "News, Media & Campus Life"),
    "yesilkampus": ("Green Campus (Yeşil Kampüs)", "News, Media & Campus Life"),
    "klasikmuzik": ("Classical Music (Albert Long Hall)", "News, Media & Campus Life"),
    "bogazicilectures": ("Boğaziçi Lectures", "News, Media & Campus Life"),
    "bogazicichronicles": ("Boğaziçi Chronicles", "News, Media & Campus Life"),
    "sosyaltesisler": ("Social Facilities (Sosyal Tesisler)", "News, Media & Campus Life"),
    "buportal": ("Boğaziçi University Portal (BUPORTAL)", "Central University"),
    "rektorluk": ("Office of the Rector (Rektörlük)", "Administrative Unit"),
    "citok": ("Sexual Harassment Prevention Office (CİTÖK)", "Administrative Unit"),
    "cbs": ("Campus GIS / Directory (CBS)", "Library & Information Services"),
    "kultursanat": ("Culture & Arts", "News, Media & Campus Life"),
    "museum": ("University Museum / Archives", "News, Media & Campus Life"),
    "arsiv": ("University Archives", "News, Media & Campus Life"),
    # Administrative Units
    "academicjobapplications": ("Academic Job Applications", "Administrative Unit"),
    "personel": ("Human Resources (Personel Dairesi)", "Administrative Unit"),
    "strateji": ("Strategy Development Department", "Administrative Unit"),
    "sks": ("Health, Culture & Sports Dept. (SKS)", "Administrative Unit"),
    "genelsekreterlik": ("Secretary General's Office", "Administrative Unit"),
    "kalite": ("Quality Assurance Commission", "Administrative Unit"),
    "etik": ("Ethics Committee", "Administrative Unit"),
    "mevzuat": ("Regulations & Legislation", "Administrative Unit"),
    "hukukmusavirligi": ("Legal Counsel Office", "Administrative Unit"),
    "yapiisleri": ("Construction & Technical Affairs", "Administrative Unit"),
    "imid": ("Administrative & Financial Affairs", "Administrative Unit"),
    "kvkk": ("Data Protection (KVKK)", "Administrative Unit"),
    "isg": ("Occupational Health & Safety (İSG)", "Administrative Unit"),
    "kurumsaliletisim": ("Corporate Communications", "Administrative Unit"),
    "satinalma": ("Procurement Office", "Administrative Unit"),
    "kutuphanedokumantasyon": ("Library & Documentation Directorate", "Administrative Unit"),
    "sgdb": ("Strategy Development Dept. (SGDB)", "Administrative Unit"),
    "icdenetim": ("Internal Audit Unit (İç Denetim)", "Administrative Unit"),
    "ickontrol": ("Internal Control Unit (İç Kontrol)", "Administrative Unit"),
    "bilgiedinme": ("Right to Information Office (Bilgi Edinme)", "Administrative Unit"),
    "iys": ("Administrative Management System (İYS)", "Administrative Unit"),
    "sayilarla": ("Boğaziçi in Numbers (Sayılarla)", "Central University"),
    "donersermaye": ("Revolving Fund Directorate", "Administrative Unit"),
}


def normalize_url(raw_url: str, base_url: str | None = None) -> str | None:
    """Resolve relative links, strip fragments/tracking params, and canonicalize syntax.

    Returns None if the URL is invalid or uses a non-HTTP(S) scheme.
    """
    if not raw_url:
        return None
    cleaned = raw_url.strip()
    if not cleaned or cleaned.startswith(("#", "mailto:", "tel:", "javascript:", "data:", "ftp:")):
        return None

    try:
        joined = urljoin(base_url, cleaned) if base_url else cleaned
        parsed = urlparse(joined)
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    if not parsed.netloc:
        return None

    # Normalize hostname and strip default ports
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = f"{hostname}:{port}" if port is not None else hostname

    # Normalize path: collapse repeated slashes and resolve dot segments
    raw_path = parsed.path or "/"
    raw_path = re.sub(r"/{2,}", "/", raw_path)
    if raw_path != "/":
        # Preserve leading slash, normalize dot segments
        norm_path = posixpath.normpath(raw_path)
        if not norm_path.startswith("/"):
            norm_path = "/" + norm_path
        # Remove trailing slash on non-root paths to avoid /tr vs /tr/ duplicates
        if norm_path != "/" and norm_path.endswith("/"):
            norm_path = norm_path.rstrip("/")
    else:
        norm_path = "/"

    # Filter out tracking query parameters and sort deterministically
    query_pairs = parse_qsl(parsed.query, keep_blank_values=False)
    filtered_pairs = [
        (k, v)
        for k, v in query_pairs
        if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
    ]
    filtered_pairs.sort(key=lambda kv: (kv[0], kv[1]))
    norm_query = urlencode(filtered_pairs, doseq=True)

    return urlunparse((scheme, netloc, norm_path, "", norm_query, ""))


def extract_domain_info(url: str) -> tuple[str, str, str]:
    """Return (host, root_domain, subdomain_label) for a URL."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    for root in ("bogazici.edu.tr", "boun.edu.tr"):
        if host == root:
            return host, root, "root"
        if host.endswith("." + root):
            sub = host[: -(len(root) + 1)]
            return host, root, sub
    parts = host.split(".")
    root = ".".join(parts[-2:]) if len(parts) >= 2 else host
    sub = ".".join(parts[:-2]) if len(parts) > 2 else "root"
    return host, root, sub


def is_allowed_domain(
    host: str,
    allowed_root_domains: Sequence[str] = ("bogazici.edu.tr", "boun.edu.tr"),
    excluded_subdomains: Iterable[str] = (),
) -> tuple[bool, str]:
    """Check whether a hostname falls under the allowed Boğaziçi root domains."""
    h = host.lower().rstrip(".")
    if not h:
        return False, "empty_host"
    excluded = {e.lower().rstrip(".") for e in excluded_subdomains}
    if h in excluded:
        return False, "excluded_subdomain"
    for root in allowed_root_domains:
        r = root.lower().rstrip(".")
        if h == r or h.endswith("." + r):
            return True, "ok"
    return False, "external_domain"


def has_repeated_path_segments(path: str) -> bool:
    """Detect crawler trap URLs like /a/b/a/b or /en/en/en."""
    segments = [s for s in path.split("/") if s]
    if len(segments) < 4:
        return False
    # Check consecutive repeated single segment (3+ times)
    for idx in range(len(segments) - 2):
        if segments[idx] == segments[idx + 1] == segments[idx + 2]:
            return True
    # Check repeated bigram (/a/b/a/b)
    for idx in range(len(segments) - 3):
        if segments[idx] == segments[idx + 2] and segments[idx + 1] == segments[idx + 3]:
            return True
    return False


def is_crawlable_url(
    url: str,
    allowed_root_domains: Sequence[str] = ("bogazici.edu.tr", "boun.edu.tr"),
    excluded_subdomains: Iterable[str] = (),
    max_url_length: int = 220,
    max_path_depth: int = 7,
    max_pagination_page: int = 3,
) -> tuple[bool, str]:
    """Validate whether a normalized URL should be enqueued for crawling."""
    if len(url) > max_url_length:
        return False, "url_too_long"

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    allowed, reason = is_allowed_domain(host, allowed_root_domains, excluded_subdomains)
    if not allowed:
        return False, reason

    path = parsed.path or "/"
    path_lower = path.lower()

    # Check non-HTML file extensions
    _, ext = posixpath.splitext(path_lower)
    if ext in EXCLUDED_EXTENSIONS:
        return False, f"excluded_extension:{ext}"

    # Check login / auth URLs
    for pat in LOGIN_PATH_PATTERNS:
        if pat.search(path_lower):
            return False, "login_or_auth"

    # Check path depth & repeating segments
    segments = [s for s in path.split("/") if s]
    if len(segments) > max_path_depth:
        return False, "excessive_path_depth"
    if has_repeated_path_segments(path_lower):
        return False, "repeated_path_trap"

    # Check calendar date paths (infinite archive/event loops)
    if CALENDAR_DATE_PATH_RE.search(path_lower) and any(
        tok in host or tok in path_lower for tok in ("takvim", "calendar", "event", "etkinlik", "archive")
    ):
        return False, "calendar_date_trap"

    # Check pagination paths like /page/12
    m_page = PAGINATION_PATH_RE.search(path_lower)
    if m_page and int(m_page.group(2)) > max_pagination_page:
        return False, "pagination_trap"

    # Check query parameters for search/calendar/pagination traps
    if parsed.query:
        qpairs = parse_qsl(parsed.query, keep_blank_values=True)
        if len(qpairs) > 3:
            return False, "too_many_query_params"
        for k, v in qpairs:
            kl = k.lower()
            if kl in TRAP_QUERY_KEYS:
                return False, f"trap_query:{kl}"
            if kl in PAGINATION_QUERY_KEYS:
                try:
                    if int(v) > max_pagination_page:
                        return False, f"pagination_query_trap:{kl}"
                except ValueError:
                    return False, f"pagination_query_nonint:{kl}"

    return True, "ok"


def classify_organizational_unit(url: str, title: str = "") -> tuple[str, str]:
    """Identify Boğaziçi organizational unit and category from URL and title."""
    host, _, sub = extract_domain_info(url)
    path_lower = (urlparse(url).path or "/").lower()
    title_lower = (title or "").lower()

    # Handle multi-level subdomains like www.cmpe.boun.edu.tr -> cmpe
    sub_parts = [p for p in sub.split(".") if p and p != "www"]
    primary_sub = sub_parts[0] if sub_parts else "root"

    # Check secondary subdomain if primary is generic (e.g. faculty.cmpe -> cmpe)
    for candidate in (primary_sub, sub_parts[-1] if sub_parts else "root"):
        if candidate in KNOWN_SUBDOMAIN_UNITS and candidate != "root":
            return KNOWN_SUBDOMAIN_UNITS[candidate]

    # Keyword heuristics on subdomain name
    if primary_sub != "root":
        if any(k in primary_sub for k in ("lab", "center", "merkez", "research", "arastirma")):
            return (f"{primary_sub.upper()} Research Unit", "Research Center / Lab")
        if any(k in primary_sub for k in ("fakulte", "faculty", "enstitu", "inst")):
            return (f"{primary_sub.upper()} Faculty/Institute", "Faculty / Institute / School")
        if any(k in primary_sub for k in ("bolum", "dept", "eng", "sci")):
            return (f"{primary_sub.upper()} Department", "Academic Department")
        if any(k in primary_sub for k in ("ogrenci", "student", "aday", "alumni", "mezun")):
            return (f"{primary_sub.upper()} Student/Campus", "Student & Academic Services")

    # Root portal path-based classification (bogazici.edu.tr/tr/... or /en/...)
    if primary_sub == "root":
        if path_lower in ("/", "/tr", "/en"):
            return ("Boğaziçi University Homepage", "Central University")
        if any(k in path_lower for k in ("/fakulte", "/faculties", "/enstitu", "/institutes", "/yuksekokul", "/schools")):
            return ("Academic Faculties & Institutes (Portal)", "Faculty / Institute / School")
        if any(k in path_lower for k in ("/bolum", "/department", "/akademik", "/academic", "/lisans", "/undergraduate", "/graduate")):
            return ("Academic Programs (Portal)", "Academic Department")
        if any(k in path_lower for k in ("/arastirma", "/research", "/merkez", "/center", "/laboratuvar")):
            return ("Research & Centers (Portal)", "Research Center / Lab")
        if any(k in path_lower for k in ("/ogrenci", "/student", "/aday", "/prospective", "/international", "/uluslararasi", "/kampus", "/campus")):
            return ("Student & Campus Info (Portal)", "Student & Academic Services")
        if any(k in path_lower for k in ("/duyuru", "/announcement", "/haber", "/news", "/etkinlik", "/event")):
            return ("Announcements & News (Portal)", "News, Media & Campus Life")
        if any(k in path_lower for k in ("/yonetim", "/administration", "/senato", "/rekt", "/mevzuat", "/kalite", "/idari", "/kurumsal", "/about", "/hakkinda", "/tarihce", "/history")):
            return ("University Administration & Governance (Portal)", "Administrative Unit")
        if any(k in path_lower for k in ("/kutuphane", "/library")):
            return ("Library Info (Portal)", "Library & Information Services")
        return ("Boğaziçi Main Portal (General)", "Central University")

    # Fallback using title keywords for unrecognized subdomains
    if any(k in title_lower for k in ("department of", "bölümü", "mühendisliği", "engineering")):
        return (f"{host} (Department)", "Academic Department")
    if any(k in title_lower for k in ("faculty of", "fakültesi", "institute", "enstitüsü", "school of")):
        return (f"{host} (Faculty/Institute)", "Faculty / Institute / School")
    if any(k in title_lower for k in ("center", "centre", "merkezi", "laboratory", "laboratuvar", "research")):
        return (f"{host} (Research Unit)", "Research Center / Lab")
    if any(k in title_lower for k in ("library", "kütüphane")):
        return (f"{host} (Library)", "Library & Information Services")
    if any(k in title_lower for k in ("directorate", "müdürlüğü", "daire başkanlığı", "koordinatörlüğü", "office of")):
        return (f"{host} (Administrative)", "Administrative Unit")

    return (f"{primary_sub} ({host})", "Other / Unclassified")
