# ============================================================
# feature_extractor.py
# Extracts all 30 features from a raw URL string,
# matching EXACTLY the columns in the Kaggle dataset.
#
# Each feature returns:  -1 (phishing signal)
#                         0 (suspicious / neutral)
#                         1 (legitimate signal)
# ============================================================

import re
import socket
import ssl
import urllib.request
import urllib.parse
from datetime import datetime

# ── Shortening services commonly abused by phishers ──────────
SHORTENING_SERVICES = re.compile(
    r'bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|tinyurl|'
    r'tr\.im|is\.gd|cli\.gs|yfrog\.com|migre\.me|ff\.im|tiny\.cc|'
    r'url4\.eu|twit\.ac|su\.pr|twurl\.nl|snipurl\.com|short\.to|'
    r'BudURL\.com|ping\.fm|post\.ly|Just\.as|bkite\.com|snipr\.com|'
    r'fic\.kr|loopt\.us|doiop\.com|short\.ie|kl\.am|wp\.me|rubyurl\.com|'
    r'om\.ly|to\.ly|bit\.do|lnkd\.in|db\.tt|qr\.ae|adf\.ly|bitly\.com|'
    r'cur\.lv|tinyurl\.com|ity\.im|q\.gs|po\.st|bc\.vc|twitthis\.com|'
    r'u\.to|j\.mp|buzurl\.com|cutt\.us|u\.bb|yourls\.org|prettylinkpro\.com|'
    r'scrnch\.me|filoops\.info|vzturl\.com|qr\.net|1url\.com|tweez\.me|'
    r'v\.gd|link\.zip\.net'
)

# ── Suspicious ports ──────────────────────────────────────────
SUSPICIOUS_PORTS = {21, 22, 23, 80, 443, 445, 1433, 1521, 3306, 3389, 8080, 8443, 8888}
STANDARD_PORTS   = {80, 443}


def _get_domain(url: str) -> str:
    """Extract the netloc (domain + port) from a URL."""
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.netloc.lower()
    except Exception:
        return ''


def _get_hostname(url: str) -> str:
    """Extract just the hostname (no port)."""
    domain = _get_domain(url)
    return domain.split(':')[0] if ':' in domain else domain


def _fetch_page(url: str, timeout: int = 5):
    """
    Try to fetch the page HTML.
    Returns (html_text, final_url, redirect_count) or (None, url, 0) on failure.
    """
    try:
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        # Count redirects manually
        redirect_count = 0
        current_url    = url
        opener = urllib.request.build_opener(urllib.request.HTTPRedirectHandler())
        with opener.open(req, timeout=timeout) as response:
            final_url      = response.geturl()
            redirect_count = 1 if final_url != url else 0
            html           = response.read(50000).decode('utf-8', errors='ignore')
        return html, final_url, redirect_count
    except Exception:
        return None, url, 0


# ════════════════════════════════════════════════════════════════
#  30 FEATURE FUNCTIONS
#  Each takes (url, parsed, html) and returns -1, 0, or 1
# ════════════════════════════════════════════════════════════════

def f01_ip_address(url, parsed, html):
    """
    If the domain part is an IP address → phishing (-1)
    Legitimate sites use domain names, not raw IPs.
    """
    hostname = _get_hostname(url)
    # IPv4 pattern
    ip4 = re.match(r'^\d{1,3}(\.\d{1,3}){3}$', hostname)
    # Hex/octal encoded IP in URL
    hex_ip = re.search(r'(0x[0-9a-fA-F]{1,2}\.){3}0x[0-9a-fA-F]{1,2}', url)
    if ip4 or hex_ip:
        return -1
    return 1


def f02_url_length(url, parsed, html):
    """
    Short URL (< 54 chars) → legitimate (1)
    Medium  (54–75)        → suspicious (0)
    Long    (> 75)         → phishing  (-1)
    """
    length = len(url)
    if length < 54:
        return 1
    elif length <= 75:
        return 0
    return -1


def f03_shortening_service(url, parsed, html):
    """
    URL uses a known shortening service → phishing (-1)
    """
    if SHORTENING_SERVICES.search(url):
        return -1
    return 1


def f04_at_symbol(url, parsed, html):
    """
    '@' in URL causes the browser to ignore everything before it.
    Presence → phishing (-1)
    """
    return -1 if '@' in url else 1


def f05_double_slash(url, parsed, html):
    """
    '//' after the scheme's '://' indicates redirection → phishing (-1)
    Check position of last '//' — if it's after position 6 (past 'http://')
    """
    pos = url.rfind('//')
    if pos > 6:
        return -1
    return 1


def f06_prefix_suffix(url, parsed, html):
    """
    Hyphen '-' in the domain name → phishing (-1)
    e.g. secure-login-bank.com
    """
    hostname = _get_hostname(url)
    # Remove www. before checking
    hostname = re.sub(r'^www\.', '', hostname)
    # Only check the main domain part, not subdomains
    parts = hostname.split('.')
    main  = parts[-2] if len(parts) >= 2 else hostname
    return -1 if '-' in main else 1


def f07_sub_domain(url, parsed, html):
    """
    Count dots in hostname (excluding www):
      1 dot  → legitimate (1)   e.g. google.com
      2 dots → suspicious (0)   e.g. mail.google.com
      3+ dots→ phishing  (-1)   e.g. login.mail.google.com
    """
    hostname = _get_hostname(url)
    hostname = re.sub(r'^www\.', '', hostname)
    dots = hostname.count('.')
    if dots == 1:
        return 1
    elif dots == 2:
        return 0
    return -1


def f08_ssl_state(url, parsed, html):
    """
    HTTPS with valid cert from trusted issuer → legitimate (1)
    HTTPS but untrusted / self-signed         → suspicious (0)
    HTTP (no SSL at all)                      → phishing  (-1)
    """
    if not url.lower().startswith('https'):
        return -1
    hostname = _get_hostname(url)
    try:
        ctx  = ssl.create_default_context()
        conn = ctx.wrap_socket(
            socket.create_connection((hostname, 443), timeout=4),
            server_hostname=hostname
        )
        cert = conn.getpeercert()
        conn.close()
        # Check cert issuer — big CAs are trusted
        issuer = str(cert.get('issuer', ''))
        trusted = any(ca in issuer for ca in [
            'DigiCert', 'Comodo', "Let's Encrypt", 'GoDaddy',
            'GlobalSign', 'Sectigo', 'Entrust', 'VeriSign', 'Google'
        ])
        return 1 if trusted else 0
    except Exception:
        return 0


def f09_domain_reg_length(url, parsed, html):
    """
    Domain registration / expiry length heuristic.
    We can't query WHOIS without external library, so use a
    URL-based heuristic: known long-lived TLDs get 1, others 0/-1.
    Actually use domain age proxy: presence of year in domain → suspicious.
    Simple safe fallback: HTTPS + no suspicious signals → 1, else -1.
    """
    # Proxy: if domain contains digits suggesting a recent year → phishing
    hostname = _get_hostname(url)
    year_pattern = re.search(r'20(1[5-9]|2[0-9])', hostname)
    if year_pattern:
        return -1
    # If long established TLD
    if re.search(r'\.(com|org|net|edu|gov|mil)$', hostname):
        return 1
    return -1


def f10_favicon(url, parsed, html):
    """
    If page loaded and favicon href loads from a different domain → phishing (-1)
    Otherwise → legitimate (1)
    """
    if html is None:
        return 1   # can't check, assume ok
    favicon_links = re.findall(
        r'<link[^>]+rel=["\'](?:shortcut )?icon["\'][^>]*href=["\']([^"\']+)["\']',
        html, re.IGNORECASE
    )
    if not favicon_links:
        return 1
    base_domain = _get_hostname(url)
    for href in favicon_links:
        if href.startswith('http'):
            fav_domain = _get_hostname(href)
            if fav_domain and fav_domain != base_domain:
                return -1
    return 1


def f11_port(url, parsed, html):
    """
    Non-standard / suspicious port in URL → phishing (-1)
    Standard (80/443) or no port          → legitimate (1)
    """
    domain = _get_domain(url)
    if ':' in domain:
        try:
            port = int(domain.split(':')[1])
            if port not in STANDARD_PORTS:
                return -1
        except ValueError:
            pass
    return 1


def f12_https_token(url, parsed, html):
    """
    'https' word appearing in the domain name itself → phishing (-1)
    e.g. https-secure-login.com
    """
    hostname = _get_hostname(url)
    return -1 if 'https' in hostname else 1


def f13_request_url(url, parsed, html):
    """
    Percentage of external objects (img, script, link) loaded from other domains.
    < 22%  → legitimate (1)
    22–61% → suspicious (0)
    > 61%  → phishing  (-1)
    """
    if html is None:
        return 1
    base = _get_hostname(url)
    # Find all src and href attributes
    all_links = re.findall(r'(?:src|href)=["\']([^"\']+)["\']', html, re.IGNORECASE)
    if not all_links:
        return 1
    external = sum(
        1 for l in all_links
        if l.startswith('http') and _get_hostname(l) != base
    )
    pct = external / len(all_links) * 100
    if pct < 22:
        return 1
    elif pct <= 61:
        return 0
    return -1


def f14_url_of_anchor(url, parsed, html):
    """
    Percentage of anchor <a> tags pointing to external or empty domains.
    < 31%  → legitimate (1)
    31–67% → suspicious (0)
    > 67%  → phishing  (-1)
    """
    if html is None:
        return 1
    base    = _get_hostname(url)
    anchors = re.findall(r'<a[^>]+href=["\']([^"\']*)["\']', html, re.IGNORECASE)
    if not anchors:
        return 1
    suspicious = 0
    for href in anchors:
        if href in ('#', '', 'javascript:void(0)', 'javascript:;'):
            suspicious += 1
        elif href.startswith('http') and _get_hostname(href) != base:
            suspicious += 1
    pct = suspicious / len(anchors) * 100
    if pct < 31:
        return 1
    elif pct <= 67:
        return 0
    return -1


def f15_links_in_tags(url, parsed, html):
    """
    Percentage of <meta>, <script>, <link> tags using external resources.
    < 17%  → legitimate (1)
    17–81% → suspicious (0)
    > 81%  → phishing  (-1)
    """
    if html is None:
        return 1
    base  = _get_hostname(url)
    tags  = re.findall(
        r'<(?:meta|script|link)[^>]+(?:src|href)=["\']([^"\']+)["\']',
        html, re.IGNORECASE
    )
    if not tags:
        return 1
    external = sum(
        1 for t in tags
        if t.startswith('http') and _get_hostname(t) != base
    )
    pct = external / len(tags) * 100
    if pct < 17:
        return 1
    elif pct <= 81:
        return 0
    return -1


def f16_sfh(url, parsed, html):
    """
    Server Form Handler: where do forms POST their data?
    Empty/about:blank action   → phishing  (-1)
    External domain action     → suspicious (0)
    Same domain / no form      → legitimate (1)
    """
    if html is None:
        return 1
    base    = _get_hostname(url)
    actions = re.findall(r'<form[^>]+action=["\']([^"\']*)["\']', html, re.IGNORECASE)
    for action in actions:
        if action.strip() in ('', 'about:blank', '#'):
            return -1
        if action.startswith('http') and _get_hostname(action) != base:
            return 0
    return 1


def f17_submitting_to_email(url, parsed, html):
    """
    Form uses mailto: action → phishing (-1)
    """
    if html is None:
        return 1
    if re.search(r'<form[^>]+action=["\']mailto:', html, re.IGNORECASE):
        return -1
    return 1


def f18_abnormal_url(url, parsed, html):
    """
    URL hostname doesn't appear in the URL's identity / WHOIS.
    Heuristic: if URL contains the brand name of a well-known site
    but the domain is different → phishing (-1).
    Also flag if the hostname has digits mixed with letters abnormally.
    """
    hostname = _get_hostname(url)
    # Flag IP-looking hostnames already caught by f01, use different heuristic:
    # Hostname contains random-looking alphanumeric (many consecutive digits)
    if re.search(r'\d{5,}', hostname):
        return -1
    return 1


def f19_redirect(url, parsed, html):
    """
    Number of redirects:
    0 redirects  → legitimate (1)
    1+ redirects → suspicious (0)   (we map ≥2 to -1 but dataset only uses 0/1)
    """
    # We stored redirect_count in parsed dict
    count = parsed.get('redirect_count', 0)
    return 0 if count >= 1 else 1


def f20_on_mouseover(url, parsed, html):
    """
    onMouseOver event changes the status bar → phishing (-1)
    """
    if html is None:
        return 1
    if re.search(r'onmouseover\s*=\s*["\'][^"\']*window\.status', html, re.IGNORECASE):
        return -1
    return 1


def f21_right_click(url, parsed, html):
    """
    Right-click is disabled via event handler → phishing (-1)
    """
    if html is None:
        return 1
    if re.search(r'addEventListener\(["\']contextmenu|oncontextmenu\s*=.*return\s*false',
                 html, re.IGNORECASE):
        return -1
    return 1


def f22_popup_window(url, parsed, html):
    """
    Popup window contains a text/input field → phishing (-1)
    """
    if html is None:
        return 1
    if re.search(r'window\.open.*prompt\s*\(|alert\s*\(|confirm\s*\(', html, re.IGNORECASE):
        return -1
    return 1


def f23_iframe(url, parsed, html):
    """
    Page uses invisible / hidden <iframe> → phishing (-1)
    """
    if html is None:
        return 1
    iframes = re.findall(r'<iframe[^>]*>', html, re.IGNORECASE)
    for iframe in iframes:
        if re.search(r'(?:width|height)\s*=\s*["\']?\s*0\s*["\']?|'
                     r'style\s*=\s*["\'][^"\']*display\s*:\s*none',
                     iframe, re.IGNORECASE):
            return -1
    return 1


def f24_age_of_domain(url, parsed, html):
    """
    Domain age heuristic (without WHOIS):
    Well-known TLDs (.com/.org/.net/.edu/.gov) that don't look freshly registered → 1
    Unknown or suspicious TLDs → -1
    """
    hostname = _get_hostname(url)
    # Remove www
    hostname = re.sub(r'^www\.', '', hostname)
    # TLD check
    trusted_tlds = re.search(r'\.(com|org|net|edu|gov|mil|co\.uk|ac\.uk)$', hostname)
    # Very short domains (3–10 chars before TLD) are more likely established
    parts = hostname.split('.')
    domain_name = parts[-2] if len(parts) >= 2 else hostname
    if trusted_tlds and 3 <= len(domain_name) <= 15:
        return 1
    return -1


def f25_dns_record(url, parsed, html):
    """
    Try to resolve the hostname via DNS.
    Resolves → legitimate (1)
    Fails    → phishing  (-1)
    """
    hostname = _get_hostname(url)
    try:
        socket.gethostbyname(hostname)
        return 1
    except socket.gaierror:
        return -1


def f26_web_traffic(url, parsed, html):
    """
    Heuristic based on domain popularity signals from URL structure.
    Very short, well-known domains → 1
    Medium familiarity             → 0
    Unknown/long/numeric           → -1
    """
    hostname = _get_hostname(url)
    hostname = re.sub(r'^www\.', '', hostname)
    parts    = hostname.split('.')
    name     = parts[-2] if len(parts) >= 2 else hostname
    # Known popular domains (basic list)
    popular = {
        'google','facebook','youtube','amazon','twitter','instagram',
        'linkedin','microsoft','apple','netflix','github','wikipedia',
        'reddit','stackoverflow','yahoo','bing','paypal','ebay',
    }
    if name in popular:
        return 1
    elif len(name) <= 8 and name.isalpha():
        return 0
    return -1


def f27_page_rank(url, parsed, html):
    """
    PageRank proxy: HTTPS + DNS resolves + well-known TLD → 1, else -1
    """
    has_https = 1 if url.lower().startswith('https') else -1
    dns_ok    = f25_dns_record(url, parsed, html)
    tld_ok    = 1 if re.search(r'\.(com|org|net|edu|gov)$', _get_hostname(url)) else -1
    score     = has_https + dns_ok + tld_ok
    return 1 if score >= 2 else -1


def f28_google_index(url, parsed, html):
    """
    Check if page returned valid HTML (proxy for being indexed).
    Has <html> and <body> tags → likely indexed (1), else (-1)
    """
    if html and re.search(r'<html', html, re.IGNORECASE) and \
               re.search(r'<body', html, re.IGNORECASE):
        return 1
    return -1


def f29_links_pointing_to_page(url, parsed, html):
    """
    Heuristic: number of inbound links proxy.
    Well-known domain → 1, medium → 0, unknown → -1
    """
    hostname = _get_hostname(url)
    hostname = re.sub(r'^www\.', '', hostname)
    parts    = hostname.split('.')
    name     = parts[-2] if len(parts) >= 2 else hostname
    popular  = {
        'google','facebook','youtube','amazon','twitter','instagram',
        'linkedin','microsoft','apple','netflix','github','wikipedia',
    }
    if name in popular:
        return 1
    elif len(name) <= 10:
        return 0
    return -1


def f30_statistical_report(url, parsed, html):
    """
    Check if the URL/IP appears in known phishing pattern lists.
    Heuristic: combines several red-flag signals.
    """
    score = 0
    hostname = _get_hostname(url)
    # IP address in hostname
    if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', hostname):
        score += 2
    # Suspicious keywords in URL
    phish_keywords = ['secure', 'account', 'update', 'login', 'verify',
                      'banking', 'confirm', 'password', 'signin', 'ebayisapi',
                      'webscr', 'cmd=_login', 'paypal']
    for kw in phish_keywords:
        if kw in url.lower():
            score += 1
    # Long URL
    if len(url) > 75:
        score += 1
    return -1 if score >= 2 else 1


# ════════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
#  Accepts a URL string, returns ordered feature vector + labels
# ════════════════════════════════════════════════════════════════

# Feature metadata: (column_name, human_label, extractor_function)
FEATURE_DEFS = [
    ("having_IPhaving_IP_Address",  "IP Address in URL",             f01_ip_address),
    ("URLURL_Length",               "URL Length",                    f02_url_length),
    ("Shortining_Service",          "URL Shortening Service",        f03_shortening_service),
    ("having_At_Symbol",            "@ Symbol in URL",               f04_at_symbol),
    ("double_slash_redirecting",    "Double Slash Redirecting",      f05_double_slash),
    ("Prefix_Suffix",               "Prefix / Suffix in Domain",     f06_prefix_suffix),
    ("having_Sub_Domain",           "Number of Sub-Domains",         f07_sub_domain),
    ("SSLfinal_State",              "SSL Final State",               f08_ssl_state),
    ("Domain_registeration_length", "Domain Registration Length",    f09_domain_reg_length),
    ("Favicon",                     "Favicon Source",                f10_favicon),
    ("port",                        "Non-Standard Port",             f11_port),
    ("HTTPS_token",                 "HTTPS Token in Domain",         f12_https_token),
    ("Request_URL",                 "Request URL External %",        f13_request_url),
    ("URL_of_Anchor",               "Anchor URL External %",         f14_url_of_anchor),
    ("Links_in_tags",               "Links in Meta/Script Tags",     f15_links_in_tags),
    ("SFH",                         "Server Form Handler (SFH)",     f16_sfh),
    ("Submitting_to_email",         "Form Submits to Email",         f17_submitting_to_email),
    ("Abnormal_URL",                "Abnormal URL",                  f18_abnormal_url),
    ("Redirect",                    "Number of Redirects",           f19_redirect),
    ("on_mouseover",                "onMouseOver Status Bar",        f20_on_mouseover),
    ("RightClick",                  "Right-Click Disabled",          f21_right_click),
    ("popUpWidnow",                 "Pop-Up Window with Input",      f22_popup_window),
    ("Iframe",                      "IFrame Redirection",            f23_iframe),
    ("age_of_domain",               "Age of Domain",                 f24_age_of_domain),
    ("DNSRecord",                   "DNS Record Exists",             f25_dns_record),
    ("web_traffic",                 "Web Traffic Rank",              f26_web_traffic),
    ("Page_Rank",                   "PageRank",                      f27_page_rank),
    ("Google_Index",                "Indexed by Google",             f28_google_index),
    ("Links_pointing_to_page",      "Links Pointing to Page",        f29_links_pointing_to_page),
    ("Statistical_report",          "Statistical Report Flag",       f30_statistical_report),
]


def extract_all_features(url: str) -> dict:
    """
    Given a raw URL string:
      1. Fetches the page (with timeout)
      2. Computes all 30 features
      3. Returns:
           {
             'vector': [30 ints in dataset column order],
             'details': [(col_name, label, value), ...],
             'url': url,
             'error': None or error message string
           }
    """
    # Normalise URL — add scheme if missing
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url

    error_msg = None

    # Fetch the page once (reused by all HTML-based features)
    html, final_url, redirect_count = _fetch_page(url)
    if html is None:
        error_msg = "Could not fetch page (timeout or connection refused). URL-only features still computed."

    parsed = {
        'scheme':         urllib.parse.urlparse(url).scheme,
        'netloc':         urllib.parse.urlparse(url).netloc,
        'path':           urllib.parse.urlparse(url).path,
        'redirect_count': redirect_count,
    }

    vector  = []
    details = []
    for col_name, label, func in FEATURE_DEFS:
        try:
            val = func(url, parsed, html)
        except Exception:
            val = 0   # safe fallback on any unexpected error
        vector.append(val)
        details.append((col_name, label, val))

    return {
        'vector':  vector,
        'details': details,
        'url':     url,
        'error':   error_msg,
    }
