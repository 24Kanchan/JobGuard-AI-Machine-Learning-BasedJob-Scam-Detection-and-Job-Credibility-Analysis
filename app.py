from datetime import datetime
import sqlite3
import pandas as pd

import streamlit as st
import joblib
import re
import os

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="JobGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
    /* ===== JobGuard AI Premium Blue + Teal Theme ===== */

    .stApp {
        background: linear-gradient(135deg, #f1f5f9 0%, #eff6ff 55%, #f0fdfa 100%);
        color: #172033;
    }

    .block-container {
        max-width: 1350px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Main headings */
    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
        color: #0f172a;
    }

    .subtitle {
        font-size: 17px;
        color: #64748b;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 24px;
        font-weight: 800;
        color: #12304a;
        margin-top: 10px;
        margin-bottom: 12px;
        border-left: 4px solid #0d9488;
        padding-left: 12px;
    }

    /* Information and disclaimer cards */
    .info-box {
        background: linear-gradient(120deg, #dbeafe, #ccfbf1);
        border: 1px solid #bfdbfe;
        border-left: 5px solid #0d9488;
        padding: 18px 22px;
        border-radius: 14px;
        margin: 20px 0;
        color: #1e3a5f;
        box-shadow: 0 5px 18px rgba(15, 23, 42, 0.05);
    }

    .result-label {
        font-size: 14px;
        font-weight: 700;
        color: #64748b;
        margin-bottom: 5px;
    }

    .result-value {
        font-size: 22px;
        font-weight: 800;
        color: #0f172a;
    }

    .disclaimer {
        background-color: #fff7ed;
        border: 1px solid #fed7aa;
        border-left: 4px solid #f59e0b;
        border-radius: 12px;
        padding: 16px;
        color: #7c2d12;
        font-size: 13px;
        margin-top: 25px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #172554 55%, #134e4a 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.2);
    }

    section[data-testid="stSidebar"] * {
        color: #f8fafc;
    }

    /* Primary buttons */
    .stButton > button,
    .stDownloadButton > button {
        width: 100%;
        border: 1px solid #0d9488;
        border-radius: 11px;
        font-weight: 750;
        padding: 0.65rem 1rem;
        color: #ffffff !important;
        background: linear-gradient(135deg, #1d4ed8 0%, #0d9488 100%);
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.18);
        transition: all 0.2s ease-in-out;
    }

    .stButton > button p,
    .stDownloadButton > button p {
        color: #ffffff !important;
        font-weight: 750;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        color: #ffffff !important;
        border-color: #0f766e;
        background: linear-gradient(135deg, #1e40af 0%, #0f766e 100%);
        box-shadow: 0 7px 18px rgba(13, 148, 136, 0.25);
        transform: translateY(-1px);
    }

    .stButton > button:focus,
    .stDownloadButton > button:focus {
        outline: 2px solid #5eead4;
        outline-offset: 2px;
    }

    /* Inputs */
    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input {
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        background-color: #ffffff;
        color: #0f172a;
    }

    .stTextInput input:focus,
    .stTextArea textarea:focus,
    .stNumberInput input:focus {
        border-color: #0d9488;
        box-shadow: 0 0 0 2px rgba(13, 148, 136, 0.14);
    }

    /* Select boxes */
    div[data-baseweb="select"] > div {
        border-radius: 10px;
        border-color: #cbd5e1;
    }

    /* Metrics */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid #dbeafe;
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 5px 18px rgba(15, 23, 42, 0.05);
    }

    /* Expanders and tabs */
    div[data-testid="stExpander"] {
        background-color: rgba(255, 255, 255, 0.82);
        border: 1px solid #dbeafe;
        border-radius: 12px;
    }

    button[data-baseweb="tab"] {
        color: #475569;
        font-weight: 700;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #0f766e;
    }

    /* Alerts and dividers */
    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border-color: #dbeafe;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem;
            padding-bottom: 2rem;
        }

        .main-title {
            font-size: 32px;
        }

        .section-title {
            font-size: 21px;
        }
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD NLP RESOURCES
# =========================================================

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# =========================================================
# LOAD SAVED ML MODELS
# =========================================================

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "job_scam_model")

tfidf = joblib.load(
    os.path.join(MODEL_PATH, "tfidf_vectorizer.pkl")
)

calibrated_svm = joblib.load(
    os.path.join(MODEL_PATH, "calibrated_svm.pkl")
)

svm_model = joblib.load(
    os.path.join(MODEL_PATH, "svm_model.pkl")
)

BEST_THRESHOLD = joblib.load(
    os.path.join(MODEL_PATH, "best_threshold.pkl")
)


# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# =========================================================
# CREDIBILITY + RISK
# =========================================================

def calculate_credibility(fake_probability):

    credibility_score = (
        1 - fake_probability
    ) * 100

    if fake_probability < 0.20:
        risk_level = "Low Risk"

    elif fake_probability < 0.50:
        risk_level = "Medium Risk"

    else:
        risk_level = "High Risk"

    return round(credibility_score, 2), risk_level


# =========================================================
# OVERALL JOB SAFETY SCORE + SMART RECOMMENDATIONS
# =========================================================

def calculate_job_safety_score(fake_probability):
    """
    Safety indicator based on the ML model's estimated fake probability.
    This is not proof that a job is genuine or fraudulent.
    """
    safety_score = (1 - float(fake_probability)) * 100
    return round(max(0, min(100, safety_score)), 2)


def generate_smart_recommendations(risk_level, red_flags):
    """
    Generate practical checks from the model risk level and detected flags.
    """
    recommendations = []

    if risk_level == "High Risk":
        recommendations.append(
            "Do not pay fees or share sensitive information until the employer "
            "and job offer have been independently verified."
        )
        recommendations.append(
            "Verify the vacancy through the company's official careers website "
            "or a trusted recruitment contact."
        )
    elif risk_level == "Medium Risk":
        recommendations.append(
            "Verify the employer, job description, salary, and recruiter details "
            "before proceeding."
        )
        recommendations.append(
            "Cross-check the vacancy on the company's official careers website."
        )
    else:
        recommendations.append(
            "Continue normal checks: confirm the vacancy and recruiter through "
            "official company channels."
        )

    flag_categories = {
        flag.get("category", "").lower()
        for flag in red_flags
    }

    if any("payment" in category for category in flag_categories):
        recommendations.append(
            "A payment-related warning was detected. Do not pay application, "
            "registration, training, or security fees without independent verification."
        )

    if any("sensitive information" in category for category in flag_categories):
        recommendations.append(
            "Do not share Aadhaar, PAN, OTP, bank, or card details with an "
            "unverified recruiter."
        )

    if any("urgency" in category or "pressure" in category
           for category in flag_categories):
        recommendations.append(
            "Do not let urgent deadlines pressure you into skipping verification."
        )

    if any("suspicious communication" in category
           for category in flag_categories):
        recommendations.append(
            "Confirm the recruiter's identity using official company contact details, "
            "not only messaging apps."
        )

    if any("money" in category or "salary" in category
           for category in flag_categories):
        recommendations.append(
            "Check whether the promised salary and benefits are realistic for the "
            "role and confirm them in writing."
        )

    if not red_flags:
        recommendations.append(
            "No rule-based red flags were detected, but this does not guarantee "
            "that the job is genuine."
        )

    # Remove duplicate recommendations while preserving order
    return list(dict.fromkeys(recommendations))


# =========================================================
# JOB ANALYSIS
# =========================================================



# =========================================================
# ADVANCED RED-FLAG DETECTION
# =========================================================

def detect_red_flags(job_text):

    text = job_text.lower()

    red_flags = []

    # 💰 Payment / Fee — context-aware detection
    payment_patterns = [
        r'\b(?:registration|application|processing|training|security|interview|onboarding)\s+(?:fee|deposit|charge)\b',
        r'\b(?:pay|paying)\b.{0,70}\b(?:fee|deposit|charge|payment)\b',
        r'\b(?:fee|deposit|charge|payment)\b.{0,40}(?:₹|\$|rs\.?)\s*[\d,]+',
        r'\b(?:pay|transfer|submit)\b.{0,60}(?:₹|\$|rs\.?)\s*[\d,]+',
        r'\bupfront payment\b',
        r'\bpayment required\b'
    ]

    # Only suppress a match when the fee/deposit is explicitly negated.
    no_fee_patterns = [
        r'\bno\s+(?:(?:application|registration|processing|training|interview|onboarding)\s+)?(?:fee|deposit|charge)\b',
        r'\bno\s+(?:application|registration)\s+(?:or\s+)?(?:application|registration)\s+fee\b',
        r'\b(?:there is|there are)\s+no\b.{0,35}\b(?:fee|deposit|charge)\b',
        r'\bwithout\s+(?:any\s+)?(?:fee|payment|deposit|charge)\b',
        r'\b(?:fee|deposit|payment)\s+(?:is\s+)?not\s+(?:required|needed|payable)\b',
        r'\bnever\s+pay\b'
    ]

    payment_detected = False

    for pattern in payment_patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            context_start = max(0, match.start() - 55)
            context = text[context_start:match.end()]

            # Check whether the specific fee/deposit phrase is negated.
            explicit_no_fee = any(
                re.search(neg_pattern, context, re.IGNORECASE)
                for neg_pattern in no_fee_patterns
            )

            if not explicit_no_fee:
                payment_detected = True
                break

        if payment_detected:
            break

    if payment_detected:
        red_flags.append({
            "category": "💰 Payment Request",
            "message": "The advertisement may request a payment or fee. Verify the context before making any payment."
        })

    # 🔐 Sensitive Personal Information
    personal_patterns = [
        r'\baadhaar\b',
        r'\bpan card\b',
        r'\bbank details\b',
        r'\bbank account\b',
        r'\baccount number\b',
        r'\botp\b',
        r'\bcredit card\b',
        r'\bdebit card\b'
    ]

    if any(re.search(pattern, text) for pattern in personal_patterns):
        red_flags.append({
            "category": "🔐 Sensitive Information",
            "message": "The advertisement requests sensitive personal or financial information."
        })

    # ⚡ Urgency / Pressure
    urgency_patterns = [
        r'\burgent\b',
        r'\bimmediately\b',
        r'\bapply now\b',
        r'\bapply immediately\b',
        r'\blimited seats\b',
        r'\blimited openings\b',
        r'\bact now\b'
    ]

    if any(re.search(pattern, text) for pattern in urgency_patterns):
        red_flags.append({
            "category": "⚡ Urgency / Pressure",
            "message": "Urgent or pressure-based language was detected."
        })

    # 📱 Suspicious Communication
    communication_patterns = [
        r'\bwhatsapp\b',
        r'\btelegram\b',
        r'\bcontact me on whatsapp\b',
        r'\bmessage us on whatsapp\b'
    ]

    if any(re.search(pattern, text) for pattern in communication_patterns):
        red_flags.append({
            "category": "📱 Suspicious Communication",
            "message": "The advertisement relies on informal messaging platforms for communication."
        })

    # 💸 Unrealistic Money / Salary
    money_patterns = [
        r'\bearn\s*(₹|\$|rs\.?)?\s*\d+',
        r'\b\d+\s*(lakh|lakhs)\b',
        r'\bhigh salary\b',
        r'\bhuge salary\b',
        r'\bguaranteed income\b',
        r'\bguaranteed earnings\b',
        r'\beasy money\b',
        r'\bquick money\b'
    ]

    if any(re.search(pattern, text) for pattern in money_patterns):
        red_flags.append({
            "category": "💸 Money / Salary",
            "message": "The advertisement contains potentially unrealistic or money-focused claims."
        })

    # 🏢 Employer Verification
    company_patterns = [
        r'\bno experience required\b',
        r'\bwork from home\b',
        r'\bhome based job\b'
    ]

    if any(re.search(pattern, text) for pattern in company_patterns):
        red_flags.append({
            "category": "🏢 Employer Verification",
            "message": "The advertisement contains limited employer-context indicators that may require verification."
        })

    # 🔗 Suspicious Link
    url_pattern = r'https?://\S+|www\.\S+'

    urls = re.findall(url_pattern, text)

    if urls:
        for url in urls:
            if (
                "bit.ly" in url
                or "tinyurl.com" in url
                or "t.co" in url
            ):
                red_flags.append({
                    "category": "🔗 Suspicious Link",
                    "message": "A shortened URL was detected. Verify the destination before opening it."
                })
                break

    return red_flags


# =========================================================
# INDEPENDENT JOB SAFETY SCORE
# =========================================================

def calculate_independent_safety_score(red_flags):
    """
    Calibrated rule-based safety indicator.
    This is not a probability that a job is fraudulent.
    """
    score = 100
    deductions = []

    # Each category is counted at most once.
    categories = {
        str(flag.get("category", "")).strip().lower()
        for flag in (red_flags or [])
        if isinstance(flag, dict)
    }

    rules = [
        ("payment request", 35,
         "Payment or fee request detected"),
        ("sensitive information", 25,
         "Sensitive personal or financial information warning"),
        ("suspicious link", 15,
         "Shortened or suspicious link detected"),
        ("urgency / pressure", 10,
         "Urgency or pressure language detected"),
        ("suspicious communication", 5,
         "Informal communication channel detected"),
        ("money / salary", 5,
         "Potentially unrealistic money or salary claim"),
        ("employer verification", 5,
         "Additional employer verification recommended"),
    ]

    for category_text, deduction, reason in rules:
        if any(category_text in category for category in categories):
            score -= deduction
            deductions.append({
                "points": deduction,
                "reason": reason
            })

    score = max(0, min(100, score))

    if score >= 80:
        level = "Fewer Rule-Based Warnings"
    elif score >= 50:
        level = "Moderate Caution"
    else:
        level = "High Caution"

    return score, level, deductions


# JOB URL / LINK ANALYSIS
# =========================================================



def check_website_technical_status(url, timeout=4):
    """Check basic DNS and HTTPS availability; not employer legitimacy."""
    import socket
    import ipaddress
    import requests
    from urllib.parse import urlparse

    result = {
        "url": url,
        "dns_status": "Not checked",
        "https_status": "Not checked",
        "availability_status": "Not checked",
        "message": ""
    }

    try:
        parsed = urlparse(str(url).strip())

        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            result["message"] = "Invalid or unsupported URL."
            return result

        hostname = parsed.hostname.lower().rstrip(".")

        if hostname == "localhost" or hostname.endswith(".local"):
            result["message"] = "Local network hostnames are not checked."
            return result

        try:
            addresses = {
                item[4][0]
                for item in socket.getaddrinfo(
                    hostname, None, type=socket.SOCK_STREAM
                )
            }
        except (socket.gaierror, OSError):
            result["dns_status"] = "Failed"
            result["message"] = "DNS resolution failed."
            return result

        result["dns_status"] = "Resolved"

        for address in addresses:
            if not ipaddress.ip_address(address).is_global:
                result["message"] = (
                    "A non-public IP address was detected; "
                    "the network request was blocked."
                )
                return result

        https_url = f"https://{hostname}"
        if parsed.port and parsed.port != 443:
            https_url = f"https://{hostname}:{parsed.port}"

        try:
            response = requests.get(
                https_url,
                timeout=timeout,
                allow_redirects=False,
                stream=True
            )
            result["https_status"] = "Responded"
            result["availability_status"] = f"HTTP {response.status_code}"
            response.close()

        except requests.exceptions.SSLError:
            result["https_status"] = "Failed"
            result["availability_status"] = "No response"
            result["message"] = "HTTPS certificate or TLS verification failed."

        except requests.exceptions.RequestException:
            result["https_status"] = "No response"
            result["availability_status"] = "No response"
            result["message"] = (
                "HTTPS request failed or timed out. "
                "This does not prove the site is fraudulent."
            )

        if not result["message"]:
            result["message"] = (
                "Technical checks completed. These results do not verify "
                "the identity or legitimacy of the employer."
            )

    except (ValueError, TypeError):
        result["message"] = "The URL could not be checked."

    return result


def analyze_job_urls(job_text):
    # Detect common web URLs and explicitly written URL schemes.
    url_pattern = (
        r'(?i)\b(?:https?://|ftp://|javascript:|data:|file://)'
        r'[^\s<>"\']+'
        r'|(?i:www\.)[^\s<>"\']+'
    )

    urls = re.findall(url_pattern, job_text or "")

    results = []

    suspicious_shorteners = [
        "bit.ly", "tinyurl.com", "t.co",
        "shorturl.at", "cutt.ly", "is.gd"
    ]

    suspicious_domains = [
        ".xyz", ".top", ".click", ".work",
        ".online", ".site", ".buzz"
    ]

    for url in urls:
        clean_url = url.rstrip(".,;:!?)]}")
        lower_url = clean_url.lower()
        risk_reasons = []

        if lower_url.startswith(("javascript:", "data:", "file://")):
            risk_reasons.append(
                "Potentially unsafe URL scheme detected; do not open this link."
            )
        elif lower_url.startswith("ftp://"):
            risk_reasons.append(
                "Unsupported URL scheme (FTP); verify the link independently."
            )
        elif lower_url.startswith("www."):
            risk_reasons.append(
                "URL has no explicit scheme; verify the destination before opening."
            )

        if any(domain in lower_url for domain in suspicious_shorteners):
            risk_reasons.append("Shortened URL detected")

        if any(domain in lower_url for domain in suspicious_domains):
            risk_reasons.append(
                "Potentially suspicious domain extension"
            )

        ip_pattern = (
            r'(?i)^https?://'
            r'(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/|$)'
        )

        if re.search(ip_pattern, clean_url):
            risk_reasons.append(
                "URL uses an IP address instead of a domain name"
            )

        results.append({
            "url": clean_url,
            "risk_reasons": risk_reasons
        })

    return results


# COMPANY & RECRUITER VERIFICATION
# =========================================================


def compare_employer_domains(website_url, recruiter_email):
    """Compare website and recruiter email domains; not proof of legitimacy."""
    from urllib.parse import urlparse

    public_domains = {
        "gmail.com", "googlemail.com", "yahoo.com",
        "outlook.com", "hotmail.com", "live.com",
        "rediffmail.com", "icloud.com", "proton.me",
        "protonmail.com"
    }

    def get_domain(value):
        value = str(value or "").strip().lower()
        if not value:
            return None
        if "://" not in value:
            value = "https://" + value
        try:
            host = (urlparse(value).hostname or "").strip(".")
            if not host or "." not in host:
                return None
            return host.encode("idna").decode("ascii").lower()
        except (ValueError, UnicodeError):
            return None

    website_domain = get_domain(website_url)
    email = str(recruiter_email or "").strip().lower()

    match = re.fullmatch(
        r"[a-z0-9._%+-]+@([a-z0-9.-]+\.[a-z]{2,})",
        email
    )
    email_domain = match.group(1) if match else None

    if not website_domain or not email_domain:
        return {
            "status": "insufficient_information",
            "website_domain": website_domain,
            "email_domain": email_domain,
            "message": (
                "A website URL and valid recruiter email are needed "
                "for domain comparison."
            )
        }

    if email_domain in public_domains:
        return {
            "status": "public_email",
            "website_domain": website_domain,
            "email_domain": email_domain,
            "message": (
                "A public email provider was detected. "
                "Verify the recruiter's identity independently."
            )
        }

    matches = (
        email_domain == website_domain
        or email_domain.endswith("." + website_domain)
        or website_domain.endswith("." + email_domain)
    )

    if matches:
        return {
            "status": "domain_match",
            "website_domain": website_domain,
            "email_domain": email_domain,
            "message": (
                "Website and email domains appear to match. "
                "This does not prove that the employer is legitimate."
            )
        }

    return {
        "status": "domain_mismatch",
        "website_domain": website_domain,
        "email_domain": email_domain,
        "message": (
            "Website and email domains differ. Verify the employer "
            "through independent official sources."
        )
    }


def analyze_company_recruiter(job_text):

    # Keep original lines for company detection because job ads often
    # place the job title on one line and the company name on the next.
    raw_text = str(job_text)
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in raw_text.replace("\r", "").split("\n")
        if line.strip()
    ]

    # Flattened version used by the remaining field-based checks.
    text = re.sub(r"\s+", " ", raw_text.replace("\r", " ").replace("\n", " ")).strip()

    lower_text = text.lower()
    findings = []

    # ---------------------------------------------------------
    # Company / Employer Detection
    # ---------------------------------------------------------
    company_name = None

    # Prefer explicit company/employer labels.
    company_patterns = [
        r'\b(?:company|employer|organization)\s*(?:name)?\s*[:\-]\s*([A-Za-z0-9&.,\'()\- ]{2,100}?)(?=\s+(?:HR|Recruiter|Hiring|Email|Phone|Contact|LinkedIn|Apply)\b|$)',
        r'\babout\s+(?:the\s+)?company\s*[:\-]\s*([A-Za-z0-9&.,\'()\- ]{2,100}?)(?=\s+(?:HR|Recruiter|Hiring|Email|Phone|Contact|LinkedIn|Apply)\b|$)'
    ]

    for pattern in company_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip(" .,-")
            if candidate:
                company_name = candidate[:120]
                break

    # Fallback: detect common company-name suffixes.
    # First inspect individual lines so a job title on the previous line
    # is not accidentally included in the company name.
    if not company_name:
        line_suffix_pattern = re.compile(
            r'(?<![A-Za-z])([A-Z][A-Za-z0-9&.\'()\-]*(?:\s+[A-Z][A-Za-z0-9&.\'()\-]*){0,6}\s+'
            r'(?:Pvt\.?\s*Ltd\.?|Private Limited|Ltd\.?|LLP|Inc\.?|Corporation|Technologies|Solutions|Systems))'
            r'\b'
        )
        for line in lines:
            match = line_suffix_pattern.search(line)
            if match:
                company_name = match.group(1).strip(" .,-")
                break

    # Final fallback for flattened text.
    if not company_name:
        suffix_pattern = (
            r'\b([A-Z][A-Za-z0-9&.\'()\- ]{2,70}?'
            r'(?:Pvt\.?\s*Ltd\.?|Private Limited|Ltd\.?|LLP|Inc\.?|'
            r'Corporation|Technologies|Solutions|Systems))\b'
        )
        match = re.search(suffix_pattern, text)
        if match:
            company_name = match.group(1).strip(" .,-")

    if company_name:
        findings.append({
            "category": "🏢 Company Information",
            "status": "found",
            "message": f"Company information found: {company_name}"
        })
    else:
        findings.append({
            "category": "🏢 Company Information",
            "status": "warning",
            "message": "No clear company/employer name was detected in the advertisement."
        })

    # ---------------------------------------------------------
    # Recruiter / Hiring Contact Detection
    # ---------------------------------------------------------
    recruiter_name = None

    recruiter_patterns = [
        r'\bHR\s*Contact\s*[:\-]\s*([A-Za-z]+(?:\s+[A-Za-z]+)*?)(?=\s+(?:Email|Phone|Contact|LinkedIn|Apply)\b|$)',
        r'\bRecruiter\s*(?:Name)?\s*[:\-]\s*([A-Za-z]+(?:\s+[A-Za-z]+)*?)(?=\s+(?:Email|Phone|Contact|LinkedIn|Apply)\b|$)',
        r'\bHiring\s+(?:Manager|Contact)\s*[:\-]\s*([A-Za-z]+(?:\s+[A-Za-z]+)*?)(?=\s+(?:Email|Phone|Contact|LinkedIn|Apply)\b|$)',
        r'\bContact\s+(?:Person|Name)\s*[:\-]\s*([A-Za-z]+(?:\s+[A-Za-z]+)*?)(?=\s+(?:Email|Phone|Contact|LinkedIn|Apply)\b|$)',
        r'\bHR\s*(?:Name)?\s*[:\-]\s*([A-Za-z]+(?:\s+[A-Za-z]+)*?)(?=\s+(?:Email|Phone|Contact|LinkedIn|Apply)\b|$)'
    ]

    for pattern in recruiter_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip(" .,-")
            if candidate:
                recruiter_name = candidate[:100]
                break

    if recruiter_name:
        findings.append({
            "category": "👤 Recruiter Information",
            "status": "found",
            "message": f"Recruiter/contact information found: {recruiter_name}"
        })
    else:
        findings.append({
            "category": "👤 Recruiter Information",
            "status": "warning",
            "message": "No clear recruiter or hiring-contact name was detected."
        })

    # ---------------------------------------------------------
    # Email Analysis
    # ---------------------------------------------------------
    emails = re.findall(
        r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}',
        text
    )

    free_email_domains = {
        "gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
        "rediffmail.com", "icloud.com", "proton.me", "protonmail.com"
    }

    if emails:
        email_domains = []
        free_email_found = False

        for email in emails:
            domain = email.split("@", 1)[1].lower()
            email_domains.append(domain)

            if domain in free_email_domains:
                free_email_found = True

        if free_email_found:
            findings.append({
                "category": "📧 Email Verification",
                "status": "warning",
                "message": "A free/public email provider was detected. Verify that the recruiter is genuinely associated with the employer."
            })
        else:
            findings.append({
                "category": "📧 Email Verification",
                "status": "found",
                "message": "A non-public email domain was detected. Independently verify that the domain belongs to the claimed employer."
            })
    else:
        findings.append({
            "category": "📧 Email Verification",
            "status": "warning",
            "message": "No email address was detected in the advertisement."
        })

    # ---------------------------------------------------------
    # Phone Number
    # ---------------------------------------------------------
    phone_pattern = r'(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\d)'
    phones = re.findall(phone_pattern, text)

    if phones:
        findings.append({
            "category": "📞 Contact Number",
            "status": "found",
            "message": f"{len(phones)} phone/contact number(s) detected. Verify the number through an independent source."
        })
    else:
        findings.append({
            "category": "📞 Contact Number",
            "status": "warning",
            "message": "No phone/contact number was detected."
        })

    # ---------------------------------------------------------
    # LinkedIn / GitHub Professional Profile
    # ---------------------------------------------------------
    professional_profile = bool(
        re.search(r'linkedin\.com|github\.com', lower_text)
    )

    if professional_profile:
        findings.append({
            "category": "💼 Professional Profile",
            "status": "found",
            "message": "A LinkedIn or GitHub profile link was detected. Verify that the profile and employer details are consistent."
        })
    else:
        findings.append({
            "category": "💼 Professional Profile",
            "status": "warning",
            "message": "No LinkedIn or GitHub profile link was detected."
        })

    # ---------------------------------------------------------
    # Overall Verification Level
    # ---------------------------------------------------------
    warning_count = sum(
        1 for item in findings
        if item["status"] == "warning"
    )

    if warning_count >= 4:
        verification_level = "Needs Strong Verification"
    elif warning_count >= 2:
        verification_level = "Needs Verification"
    else:
        verification_level = "More Information Available"

    return findings, verification_level

def analyze_job(job_text):

    cleaned = clean_text(job_text)

    job_tfidf = tfidf.transform(
        [cleaned]
    )

    fake_probability = (
        calibrated_svm
        .predict_proba(job_tfidf)[0][1]
    )

    credibility_score, risk_level = (
        calculate_credibility(
            fake_probability
        )
    )

    prediction = int(
        fake_probability >= BEST_THRESHOLD
    )

    prediction_label = (
        "Fake Job"
        if prediction == 1
        else "Real Job"
    )

    # Advanced Explainable AI
    # Positive contributions move the Linear SVM decision toward Fake Job;
    # negative contributions move it toward Real Job.
    feature_names = tfidf.get_feature_names_out()
    coefficients = svm_model.coef_[0]
    feature_values = job_tfidf.toarray()[0]
    contributions = feature_values * coefficients
    non_zero_indices = job_tfidf.nonzero()[1]

    fake_job_factors = []
    real_job_factors = []

    for idx in non_zero_indices:
        contribution = float(contributions[idx])
        feature = str(feature_names[idx])

        if contribution > 0:
            fake_job_factors.append((feature, contribution))
        elif contribution < 0:
            real_job_factors.append((feature, contribution))

    fake_job_factors = sorted(
        fake_job_factors, key=lambda x: x[1], reverse=True
    )[:7]

    real_job_factors = sorted(
        real_job_factors, key=lambda x: x[1]
    )[:5]

    # Preserve the existing variable used by the current UI and PDF.
    suspicious_factors = fake_job_factors

    # Advanced Red-Flag Detection
    red_flags = detect_red_flags(job_text)

    return (
        prediction_label,
        fake_probability,
        credibility_score,
        risk_level,
        suspicious_factors,
        real_job_factors,
        red_flags
    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        "# 🛡️ JobGuard AI"
    )

    st.markdown(
        "### Job Scam Detection"
    )

    st.write(
        "AI-powered job credibility analysis "
        "using NLP and Machine Learning."
    )

    st.divider()

    st.markdown("### 🔬 Technology")

    st.write("• TF-IDF NLP")
    st.write("• Linear SVM")
    st.write("• Probability Calibration")
    st.write("• Explainable AI")

    st.divider()

    st.markdown("### 📊 Risk Levels")

    st.write("🟢 Low Risk — Below 20%")
    st.write("🟡 Medium Risk — 20% to 50%")
    st.write("🔴 High Risk — 50% or above")

    st.divider()

    st.caption(
        "MCA Project • Job Scam Detection System"
    )


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown("""
<div style="
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
    padding: 42px 45px;
    border-radius: 22px;
    margin-bottom: 25px;
    box-shadow: 0 12px 35px rgba(15, 23, 42, 0.25);
    color: white;
">
<div style="
    font-size: 14px;
    color: #bfdbfe;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 10px;
">
🛡️ AI-POWERED JOB SAFETY PLATFORM
</div>

<div style="
    font-size: 44px;
    font-weight: 800;
    color: white;
    margin-bottom: 8px;
">
JobGuard AI
</div>

<div style="
    font-size: 21px;
    color: #dbeafe;
    font-weight: 600;
    margin-bottom: 18px;
">
Detect. Verify. Stay Safe.
</div>

<div style="
    font-size: 14px;
    color: #e0f2fe;
    max-width: 760px;
    line-height: 1.7;
">
Machine Learning-Based Job Scam Detection and Job Credibility Analysis using NLP, TF-IDF, Linear SVM and Explainable AI.
</div>

</div>
""", unsafe_allow_html=True)






st.markdown(
    """
    <div class="info-box">
    <b>🔍 Protect yourself from suspicious job offers.</b><br>
    Paste a complete job advertisement below to analyze
    its estimated fraud risk, credibility score and
    suspicious factors.
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# JOB INPUT
# =========================================================

st.markdown(
    '<div class="section-title">'
    '📄 Analyze Job Advertisement'
    '</div>',
    unsafe_allow_html=True
)

job_text = st.text_area(
    "Paste the complete job advertisement:",
    height=300,
    placeholder=(
        "Paste job title, company information, "
        "description, requirements, salary, benefits "
        "and other available details..."
    ),
    label_visibility="visible"
)


analyze_button = st.button(
    "🔍  Analyze Job Advertisement"
)



# ==============================
# PREDICTION HISTORY DATABASE
# ==============================

def save_prediction(
    prediction,
    fake_probability,
    credibility_score,
    risk_level,
    independent_safety_score=None,
    safety_level=None,
    red_flags=None
):
    import json

    red_flags = red_flags or []

    payment_flag_count = sum(
        1 for flag in red_flags
        if "payment request" in str(flag.get("category", "")).lower()
    )

    critical_keywords = (
        "payment request",
        "sensitive information",
        "suspicious link"
    )

    critical_flag_count = sum(
        1 for flag in red_flags
        if any(
            keyword in str(flag.get("category", "")).lower()
            for keyword in critical_keywords
        )
    )

    conn = sqlite3.connect("jobguard_history.db")

    try:
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO prediction_history (
                prediction,
                fake_probability,
                credibility_score,
                risk_level,
                independent_safety_score,
                safety_level,
                red_flags_json,
                payment_flag_count,
                critical_flag_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            prediction,
            fake_probability,
            credibility_score,
            risk_level,
            independent_safety_score,
            safety_level,
            json.dumps(red_flags, ensure_ascii=False),
            payment_flag_count,
            critical_flag_count
        ))

        conn.commit()

    finally:
        conn.close()


def get_prediction_history():
    conn = sqlite3.connect("jobguard_history.db")

    try:
        df = pd.read_sql_query("""
            SELECT
                id,
                prediction,
                fake_probability,
                credibility_score,
                risk_level,
                independent_safety_score,
                safety_level,
                red_flags_json,
                payment_flag_count,
                critical_flag_count,
                created_at
            FROM prediction_history
            ORDER BY id DESC
        """, conn)
    finally:
        conn.close()

    return df

# =========================================================

# =========================================================
# PDF ANALYSIS REPORT
# =========================================================

def generate_pdf_analysis_report(
    prediction,
    fake_probability,
    credibility_score,
    risk_level,
    independent_safety_score,
    safety_level,
    red_flags,
    recommendations,
    suspicious_factors,
    real_job_factors,
    job_text
):
    from io import BytesIO
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        HRFlowable
    )

    # Use fonts bundled with this project so PDF export works outside Google Colab.
    # The bundled DejaVu Sans fonts support Unicode text, including the Indian rupee sign.
    project_dir = os.path.dirname(os.path.abspath(__file__))
    regular_font = os.path.join(project_dir, "assets", "fonts", "DejaVuSans.ttf")
    bold_font = os.path.join(project_dir, "assets", "fonts", "DejaVuSans-Bold.ttf")

    if not os.path.isfile(regular_font) or not os.path.isfile(bold_font):
        raise FileNotFoundError(
            "PDF fonts are missing. Keep the assets/fonts folder with the JobGuard AI project."
        )

    pdfmetrics.registerFont(TTFont("JGUnicode", regular_font))
    pdfmetrics.registerFont(TTFont("JGUnicode-Bold", bold_font))
    pdfmetrics.registerFontFamily(
        "JGUnicode",
        normal="JGUnicode",
        bold="JGUnicode-Bold",
        italic="JGUnicode",
        boldItalic="JGUnicode-Bold",
    )

    def safe_text(value):
        text_value = str(value if value is not None else "")
        return escape(text_value).replace("\n", "<br/>")

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title="JobGuard AI - Job Analysis Report",
        author="JobGuard AI"
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="JGTitle",
        parent=styles["Title"],
        fontName="JGUnicode-Bold",
        fontSize=21,
        leading=26,
        textColor=colors.HexColor("#1d4ed8"),
        alignment=TA_CENTER,
        spaceAfter=5
    ))

    styles.add(ParagraphStyle(
        name="JGSubtitle",
        parent=styles["Normal"],
        fontName="JGUnicode",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#475569"),
        alignment=TA_CENTER,
        spaceAfter=14
    ))

    styles.add(ParagraphStyle(
        name="JGSection",
        parent=styles["Heading2"],
        fontName="JGUnicode-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=12,
        spaceAfter=7
    ))

    styles.add(ParagraphStyle(
        name="JGBody",
        parent=styles["BodyText"],
        fontName="JGUnicode",
        fontSize=9,
        leading=13,
        spaceAfter=5
    ))

    story = []

    story.append(Paragraph("JobGuard AI", styles["JGTitle"]))
    story.append(Paragraph(
        "JOB SCAM DETECTION AND CREDIBILITY ANALYSIS REPORT",
        styles["JGSubtitle"]
    ))
    story.append(Paragraph(
        "Generated: " + datetime.now().strftime("%d %b %Y, %I:%M %p"),
        styles["JGBody"]
    ))
    story.append(HRFlowable(
        width="100%",
        thickness=1,
        color=colors.HexColor("#cbd5e1"),
        spaceAfter=10
    ))

    story.append(Paragraph("1. Prediction Summary", styles["JGSection"]))

    summary_data = [
        ["Metric", "Analysis Result"],
        ["ML Prediction", str(prediction)],
        ["Fake Probability", f"{float(fake_probability) * 100:.2f}%"],
        ["Credibility Score", f"{float(credibility_score):.2f}/100"],
        ["ML Risk Level", str(risk_level)],
        [
            "Independent Safety Score",
            (
                f"{float(independent_safety_score):.1f}/100"
                if independent_safety_score is not None
                else "Not available"
            )
        ],
        ["Rule-Based Safety Level", str(safety_level or "Not available")]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[65 * mm, 95 * mm],
        repeatRows=1
    )
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4ed8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "JGUnicode-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "JGUnicode-Bold"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (1, 1), (-1, -1), "JGUnicode"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(summary_table)

    story.append(Paragraph("2. Detected Red Flags", styles["JGSection"]))

    if red_flags:
        for flag in red_flags:
            if isinstance(flag, dict):
                raw_category = str(flag.get("category", "Warning"))
                raw_category = re.sub(r"^[^\w₹]+", "", raw_category).strip()
                category = safe_text(raw_category)
                description = safe_text(
                    flag.get("description")
                    or flag.get("reason")
                    or "A rule-based warning pattern was detected."
                )
                story.append(Paragraph(
                    f"<b>{category}</b>: {description}",
                    styles["JGBody"]
                ))
            else:
                flag_text = str(flag if flag is not None else "").strip()
                # Remove leading emoji/symbols and use a plain text bullet.
                flag_text = re.sub(r"^[^\w₹]+", "", flag_text).strip()
                story.append(Paragraph(
                    "- " + safe_text(flag_text),
                    styles["JGBody"]
                ))
    else:
        story.append(Paragraph(
            "No configured red-flag patterns were detected.",
            styles["JGBody"]
        ))

    story.append(Paragraph("3. Smart Recommendations", styles["JGSection"]))

    if recommendations:
        for number, recommendation in enumerate(recommendations, start=1):
            story.append(Paragraph(
                f"{number}. {safe_text(recommendation)}",
                styles["JGBody"]
            ))
    else:
        story.append(Paragraph(
            "Independently verify the employer and vacancy before applying.",
            styles["JGBody"]
        ))

    story.append(Paragraph(
        "4. Explainable AI - Model Contributions",
        styles["JGSection"]
    ))

    story.append(Paragraph(
        "Words Indicating Fake Job",
        styles["JGSection"]
    ))

    if suspicious_factors:
        for factor in suspicious_factors:
            if isinstance(factor, (tuple, list)) and len(factor) >= 2:
                try:
                    contribution = f"{float(factor[1]):+.3f}"
                except (TypeError, ValueError):
                    contribution = str(factor[1])

                story.append(Paragraph(
                    f"<b>{safe_text(factor[0])}</b> "
                    f"(contribution: {safe_text(contribution)})",
                    styles["JGBody"]
                ))
    else:
        story.append(Paragraph(
            "No positive model contributions were identified.",
            styles["JGBody"]
        ))

    story.append(Paragraph(
        "Words Indicating Real Job",
        styles["JGSection"]
    ))

    if real_job_factors:
        for factor in real_job_factors:
            if isinstance(factor, (tuple, list)) and len(factor) >= 2:
                try:
                    contribution = f"{float(factor[1]):+.3f}"
                except (TypeError, ValueError):
                    contribution = str(factor[1])

                story.append(Paragraph(
                    f"<b>{safe_text(factor[0])}</b> "
                    f"(contribution: {safe_text(contribution)})",
                    styles["JGBody"]
                ))
    else:
        story.append(Paragraph(
            "No negative model contributions were identified.",
            styles["JGBody"]
        ))

    story.append(Paragraph(
        "Interpretation: positive contributions move the Linear SVM "
        "decision toward Fake Job; negative contributions move it toward "
        "Real Job. These signals are not proof of legitimacy or fraud.",
        styles["JGBody"]
    ))

    story.append(Paragraph("5. Job Advertisement Analyzed", styles["JGSection"]))

    # Include the submitted text in the report; limit length for readability.
    job_excerpt = str(job_text or "").strip()[:6000]
    if job_excerpt:
        story.append(Paragraph(safe_text(job_excerpt), styles["JGBody"]))
    else:
        story.append(Paragraph(
            "No job advertisement text was available.",
            styles["JGBody"]
        ))

    story.append(Spacer(1, 8))
    story.append(HRFlowable(
        width="100%",
        thickness=0.6,
        color=colors.HexColor("#cbd5e1"),
        spaceAfter=8
    ))

    story.append(Paragraph("Important Disclaimer", styles["JGSection"]))
    story.append(Paragraph(
        "This report contains model-generated estimates and rule-based text "
        "indicators. It is not definitive proof that a job is fraudulent or "
        "legitimate. A low model-estimated fraud probability does not override "
        "serious safety warnings. Independently verify the employer, official "
        "company domain, vacancy, and recruiter. Do not pay suspicious fees "
        "or share sensitive financial information with an unverified party.",
        styles["JGBody"]
    ))

    doc.build(story)
    return buffer.getvalue()



# ANALYSIS
# =========================================================

if analyze_button and job_text.strip():
    st.session_state["jobguard_last_analyzed_text"] = job_text

if analyze_button or (
    bool(job_text.strip())
    and st.session_state.get("jobguard_last_analyzed_text") == job_text
):

    if not job_text.strip():

        st.warning(
            "⚠️ Please enter a job advertisement first."
        )

    else:

        with st.spinner(
            "Analyzing job advertisement..."
        ):

            (
                prediction,
                fake_probability,
                credibility_score,
                risk_level,
                suspicious_factors,
                real_job_factors,
                red_flags
            ) = analyze_job(job_text)


        # =========================================================
        # ADVANCED RED-FLAG DETECTION
        # =========================================================

        st.markdown("## 🚩 Red-Flag Detection")

        st.caption("Rule-based indicators that may require additional verification.")

        if red_flags:

            st.warning(f"🚩 {len(red_flags)} Red Flag(s) Detected")

            st.caption(
                "These indicators do not prove that a job is fraudulent. "
                "Verify the employer and job offer carefully."
            )

            for flag in red_flags:

                st.markdown(f"### {flag['category']}")

                st.info(flag["message"])

        else:

            st.success("✅ No Major Red Flags Detected")

            st.caption(
                "No major rule-based warning indicators were found. "
                "Always verify the employer independently."
            )

        st.divider()


        st.divider()

        # =========================================================
        # JOB URL / LINK ANALYSIS
        # =========================================================

        st.markdown("## 🔗 Job URL / Link Analysis")
        st.caption("Checks URLs found in the job advertisement for basic risk indicators.")

        url_results = analyze_job_urls(job_text)

        if url_results:
            st.info(f"🔗 {len(url_results)} URL(s) detected in this job advertisement.")

            for result in url_results:
                st.markdown(f"### 🌐 {result['url']}")

                technical = check_website_technical_status(result["url"])

                with st.expander("Website Technical Checks"):
                    st.write(f"**DNS:** {technical['dns_status']}")
                    st.write(f"**HTTPS:** {technical['https_status']}")
                    st.write(
                        f"**Availability:** "
                        f"{technical['availability_status']}"
                    )
                    st.caption(technical["message"])

                if result["risk_reasons"]:
                    for reason in result["risk_reasons"]:
                        st.warning(f"⚠️ {reason}")
                else:
                    st.success("✅ No basic URL risk indicators detected")
        else:
            st.success("🔗 No URLs detected in the job advertisement.")

        st.caption("⚠️ URL indicators are warning signals only and do not prove that a website is fraudulent.")

        st.divider()


        # =========================================================
        # COMPANY & RECRUITER VERIFICATION
        # =========================================================

        st.markdown("## 🏢 Company & Recruiter Verification")
        st.caption("Checks whether the advertisement contains useful employer and recruiter information.")

        verification_findings, verification_level = analyze_company_recruiter(job_text)

        # Preliminary website and recruiter email domain comparison.
        job_text_lower = str(job_text).lower()

        email_matches = re.findall(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            str(job_text)
        )

        # Prefer URLs explicitly labelled as the company website.
        website_match = re.search(
            r"(?:company website|official website|website|careers page)"
            r"\s*[:\-]?\s*(https?://[^\s<>\"']+|www\.[^\s<>\"']+)",
            str(job_text),
            re.IGNORECASE
        )

        company_website = website_match.group(1).rstrip(".,;:") if website_match else None

        if company_website and email_matches:
            domain_result = compare_employer_domains(
                company_website, email_matches[0]
            )

            st.markdown("### 🌐 Website–Email Domain Check")
            st.write(f"Website domain: {domain_result['website_domain'] or 'Not detected'}")
            st.write(f"Recruiter email domain: {domain_result['email_domain'] or 'Not detected'}")

            if domain_result["status"] == "domain_match":
                st.success(domain_result["message"])
            elif domain_result["status"] in ("public_email", "domain_mismatch"):
                st.warning(domain_result["message"])
            else:
                st.info(domain_result["message"])

        else:
            st.markdown("### 🌐 Website–Email Domain Check")
            st.info(
                "A clearly labelled company website URL and recruiter email "
                "were not both detected. Add details to the job advertisement "
                "to enable this comparison."
            )

        if verification_level == "Needs Strong Verification":
            st.error("🔴 Needs Strong Verification")
        elif verification_level == "Needs Verification":
            st.warning("🟡 Needs Verification")
        else:
            st.success("🟢 More Employer Information Available")

        for item in verification_findings:
            if item["status"] == "found":
                st.success(f"{item['category']} — {item['message']}")
            else:
                st.warning(f"{item['category']} — {item['message']}")

        st.caption(
            "⚠️ These checks only analyze information present in the advertisement. "
            "They do not confirm that a company or recruiter is genuine. Verify independently using official sources."
        )

        st.divider()

        # =================================================
        # =================================================
        # RESULT
        # =================================================

        if prediction == "Real Job":
            prediction_icon = "✅"
            prediction_text = "REAL JOB"
        else:
            prediction_icon = "🚨"
            prediction_text = "FAKE JOB"

        if risk_level == "High Risk":
            risk_icon = "🔴"
            risk_text = "HIGH RISK"
            risk_message = (
                "This job has a high model-estimated risk of being fraudulent. "
                "Verify the company, recruiter and job details carefully before applying."
            )
        elif risk_level == "Medium Risk":
            risk_icon = "🟡"
            risk_text = "MEDIUM RISK"
            risk_message = (
                "This job has a moderate model-estimated risk. "
                "Perform additional verification before sharing personal information "
                "or making any payment."
            )
        else:
            risk_icon = "🟢"
            risk_text = "LOW RISK"
            risk_message = (
                "This job has a low model-estimated risk based on the available job text. "
                "Normal verification is still recommended."
            )

        st.markdown(
            '<div style="background:linear-gradient(135deg,#0f172a,#1e3a8a);'
            'padding:24px;border-radius:18px;margin-top:10px;margin-bottom:20px;color:white;">'
            '<div style="font-size:13px;font-weight:700;letter-spacing:1.5px;color:#bfdbfe;">'
            '📊 JOB CREDIBILITY ANALYSIS</div>'
            '<div style="font-size:25px;font-weight:800;margin-top:6px;">'
            'AI-Powered Job Safety Assessment</div>'
            '<div style="font-size:13px;color:#dbeafe;margin-top:6px;">'
            'Results generated using NLP, TF-IDF, calibrated Linear SVM and Explainable AI.'
            '</div></div>',
            unsafe_allow_html=True
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(
                '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                'border-radius:14px;padding:18px;min-height:125px;">'
                '<div style="font-size:11px;color:#64748b;font-weight:700;">'
                'PREDICTION</div>'
                f'<div style="font-size:23px;font-weight:800;margin-top:12px;">'
                f'{prediction_icon} {prediction_text}</div></div>',
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                'border-radius:14px;padding:18px;min-height:125px;">'
                '<div style="font-size:11px;color:#64748b;font-weight:700;">'
                'FAKE PROBABILITY</div>'
                f'<div style="font-size:28px;font-weight:800;margin-top:10px;">'
                f'{fake_probability * 100:.2f}%</div>'
                '<div style="font-size:12px;color:#64748b;margin-top:6px;">'
                'Model-estimated fraud probability</div></div>',
                unsafe_allow_html=True
            )

        with col3:
            st.markdown(
                '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                'border-radius:14px;padding:18px;min-height:125px;">'
                '<div style="font-size:11px;color:#64748b;font-weight:700;">'
                'CREDIBILITY SCORE</div>'
                f'<div style="font-size:28px;font-weight:800;margin-top:10px;">'
                f'{credibility_score}/100</div>'
                '<div style="font-size:12px;color:#64748b;margin-top:6px;">'
                'Higher score = more credible</div></div>',
                unsafe_allow_html=True
            )

        with col4:
            st.markdown(
                '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                'border-radius:14px;padding:18px;min-height:125px;">'
                '<div style="font-size:11px;color:#64748b;font-weight:700;">'
                'RISK LEVEL</div>'
                f'<div style="font-size:23px;font-weight:800;margin-top:12px;">'
                f'{risk_icon} {risk_text}</div></div>',
                unsafe_allow_html=True
            )

        # =========================================================
        # INDEPENDENT JOB SAFETY SCORE
        # =========================================================

        independent_safety_score, safety_level, safety_deductions = (
            calculate_independent_safety_score(red_flags)
        )

        # Save to history only when the user explicitly analyzes.
        # PDF/chat reruns must not create duplicate history entries.
        if analyze_button:
            save_prediction(
                prediction,
                fake_probability,
                credibility_score,
                risk_level,
                independent_safety_score=independent_safety_score,
                safety_level=safety_level,
                red_flags=red_flags
            )

        # Save latest analysis context for chatbot
        st.session_state["jobguard_chat_context"] = {
            "prediction": prediction,
            "fake_probability": float(fake_probability),
            "credibility_score": float(credibility_score),
            "safety_score": float(independent_safety_score),
            "safety_level": safety_level,
            "red_flags": red_flags,
            "recommendations": generate_smart_recommendations(
                risk_level, red_flags
            ),
            "job_text": job_text,
            "risk_level": risk_level,
        }

        if "jobguard_chat_history" not in st.session_state:
            st.session_state["jobguard_chat_history"] = []

        st.markdown("## 🛡️ Independent Job Safety Score")
        safety_col1, safety_col2 = st.columns([1, 2])

        with safety_col1:
            st.metric(
                "Rule-Based Safety Indicator",
                f"{independent_safety_score}/100"
            )
            st.progress(independent_safety_score / 100)

        with safety_col2:
            if safety_level == "Fewer Rule-Based Warnings":
                st.success(f"🟢 {safety_level}")
            elif safety_level == "Moderate Caution":
                st.warning(f"🟡 {safety_level}")
            else:
                st.error(f"🔴 {safety_level}")

            st.caption(
                "This indicator reflects detected warning patterns. "
                "It is not a fraud probability or proof that a job is genuine."
            )

        if safety_deductions:
            st.markdown("### Why was the score reduced?")
            for deduction in safety_deductions:
                st.markdown(
                    f"- **-{deduction['points']} points:** "
                    f"{deduction['reason']}"
                )
        else:
            st.info(
                "No configured rule-based warnings were detected. "
                "Independent verification is still recommended."
            )

        st.divider()

        # =========================================================
        # SMART RECOMMENDATIONS
        # =========================================================

        # CRITICAL SAFETY WARNING — single consolidated block
        critical_categories = {
            flag.get("category", "").lower()
            for flag in red_flags
        }

        payment_warning = any(
            "payment request" in category
            for category in critical_categories
        )

        sensitive_info_warning = any(
            "sensitive information" in category
            for category in critical_categories
        )

        suspicious_link_warning = any(
            "suspicious link" in category
            for category in critical_categories
        )

        if payment_warning or sensitive_info_warning or suspicious_link_warning:
            st.error(
                "🚨 HIGH CAUTION — MANUAL VERIFICATION REQUIRED",
                icon="⚠️"
            )

            if payment_warning:
                st.warning(
                    "A payment or fee request was detected. Do not pay "
                    "registration, application, training, or security fees "
                    "before independently verifying the employer and vacancy."
                )

            if sensitive_info_warning:
                st.warning(
                    "A request for sensitive personal or financial information "
                    "was detected. Do not share OTPs, banking details, or "
                    "identity documents with an unverified recruiter."
                )

            if suspicious_link_warning:
                st.warning(
                    "A potentially suspicious shortened link was detected. "
                    "Verify its destination independently before opening it."
                )

            st.caption(
                "This warning is based on detected text patterns. It does not "
                "prove that the job is fraudulent; verify the employer independently."
            )

        recommendations = generate_smart_recommendations(
            risk_level,
            red_flags
        )

        st.markdown("## 💡 Smart Recommendations")
        st.caption(
            "Practical next steps based on the model risk level and detected red flags."
        )

        for index, recommendation in enumerate(recommendations, start=1):
            st.markdown(f"{index}. {recommendation}")

        st.caption(
            "Always independently verify the employer and vacancy through official sources."
        )

        # =========================================================
        # DOWNLOADABLE PDF ANALYSIS REPORT
        # =========================================================

        try:
            pdf_bytes = generate_pdf_analysis_report(
                prediction=prediction,
                fake_probability=fake_probability,
                credibility_score=credibility_score,
                risk_level=risk_level,
                independent_safety_score=independent_safety_score,
                safety_level=safety_level,
                red_flags=red_flags,
                recommendations=recommendations,
                suspicious_factors=suspicious_factors,
                real_job_factors=real_job_factors,
                job_text=job_text
            )

            st.download_button(
                label="📄 Download PDF Analysis Report",
                data=pdf_bytes,
                file_name=(
                    "JobGuard_AI_Report_"
                    + datetime.now().strftime("%Y%m%d_%H%M%S")
                    + ".pdf"
                ),
                mime="application/pdf",
                key="download_jobguard_pdf_report"
            )

        except Exception as exc:
            st.error(
                "PDF report could not be generated. "
                "Check the Colab log for details."
            )
            print("PDF report generation error:", repr(exc))

        st.divider()

        st.markdown(
            '<div style="margin-top:22px;font-size:15px;font-weight:800;">'
            '📈 Risk & Credibility Overview</div>',
            unsafe_allow_html=True
        )

        risk_col, credibility_col = st.columns(2)

        with risk_col:
            st.markdown(
                '<div style="font-size:12px;color:#64748b;margin-bottom:6px;">'
                'Fake Probability</div>',
                unsafe_allow_html=True
            )
            st.progress(float(fake_probability))

        with credibility_col:
            st.markdown(
                '<div style="font-size:12px;color:#64748b;margin-bottom:6px;">'
                'Credibility Score</div>',
                unsafe_allow_html=True
            )
            st.progress(float(credibility_score / 100))

        st.markdown(
            '<div style="margin-top:20px;font-size:15px;font-weight:800;">'
            '💡 Risk Interpretation</div>',
            unsafe_allow_html=True
        )

        if risk_level == "High Risk":
            st.error(risk_message)
        elif risk_level == "Medium Risk":
            st.warning(risk_message)
        else:
            st.success(risk_message)


        # =================================================
        # SUSPICIOUS FACTORS
        # =================================================

        st.divider()

        st.markdown(
            '<div style="font-size:18px;font-weight:800;margin-bottom:6px;">'
            '⚠️ Explainable AI — Suspicious Factors</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div style="font-size:13px;color:#64748b;margin-bottom:16px;">'
            'These words or phrases contributed toward the model fake-job prediction.'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown("#### 🚩 Words Indicating Fake Job")
        st.caption(
            "Positive contributions move the Linear SVM decision toward Fake Job. "
            "These are model signals, not proof of fraud."
        )

        if suspicious_factors:
            for feature, score in suspicious_factors:
                st.markdown(
                    '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                    'border-left:4px solid #f59e0b;border-radius:10px;'
                    'padding:11px 15px;margin-bottom:8px;">'
                    f'<span style="font-size:14px;font-weight:700;color:#1e293b;">'
                    f'🔸 {feature}</span>'
                    f'<span style="float:right;font-size:12px;font-weight:700;'
                    f'color:#b45309;background:#fef3c7;padding:5px 9px;'
                    f'border-radius:20px;">Contribution: {score:.4f}</span>'
                    '</div>',
                    unsafe_allow_html=True
                )
        else:
            st.info("No positive word contributions were found for this job ad.")

        st.markdown("#### ✅ Words Indicating Real Job")
        st.caption(
            "Negative contributions move the Linear SVM decision toward Real Job. "
            "They do not establish that an employer is legitimate."
        )

        if real_job_factors:
            for feature, score in real_job_factors:
                st.markdown(
                    '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                    'border-left:4px solid #16a34a;border-radius:10px;'
                    'padding:11px 15px;margin-bottom:8px;">'
                    f'<span style="font-size:14px;font-weight:700;color:#1e293b;">'
                    f'🔹 {feature}</span>'
                    f'<span style="float:right;font-size:12px;font-weight:700;'
                    f'color:#166534;background:#dcfce7;padding:5px 9px;'
                    f'border-radius:20px;">Contribution: {score:.4f}</span>'
                    '</div>',
                    unsafe_allow_html=True
                )
        else:
            st.info("No negative word contributions were found for this job ad.")


        # DISCLAIMER
        # =================================================

        st.markdown(
            '<div class="disclaimer">'
            '<b>Important:</b> The credibility score, '
            'fake probability and risk level are '
            'model-generated indicators. They should not '
            'be treated as definitive proof that a job is '
            'fraudulent or legitimate. Always verify the '
            'employer and job offer independently.'
            '</div>',
            unsafe_allow_html=True
        )




        # =================================================
        # VERIFICATION TIPS
        # =================================================

        st.markdown(
            '<div style="font-size:18px;font-weight:800;margin-top:24px;margin-bottom:6px;">'
            '🛡️ Job Verification Tips'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div style="font-size:13px;color:#64748b;margin-bottom:14px;">'
            'Before applying, use these checks to protect yourself from suspicious job offers.'
            '</div>',
            unsafe_allow_html=True
        )

        tips_col1, tips_col2 = st.columns(2)

        with tips_col1:
            st.markdown(
                '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                'border-radius:12px;padding:15px;margin-bottom:10px;">'
                '<b>🔎 Verify the Company</b><br>'
                '<span style="font-size:12px;color:#64748b;">'
                'Check the official company website and genuine contact details.'
                '</span></div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                'border-radius:12px;padding:15px;margin-bottom:10px;">'
                '<b>💰 Never Pay to Get a Job</b><br>'
                '<span style="font-size:12px;color:#64748b;">'
                'Be cautious if a recruiter asks for registration, training or processing fees.'
                '</span></div>',
                unsafe_allow_html=True
            )

        with tips_col2:
            st.markdown(
                '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                'border-radius:12px;padding:15px;margin-bottom:10px;">'
                '<b>📧 Check the Recruiter</b><br>'
                '<span style="font-size:12px;color:#64748b;">'
                'Verify recruiter identity and whether the email belongs to the company.'
                '</span></div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div style="background:#ffffff;border:1px solid #e2e8f0;'
                'border-radius:12px;padding:15px;margin-bottom:10px;">'
                '<b>🔐 Protect Personal Information</b><br>'
                '<span style="font-size:12px;color:#64748b;">'
                'Do not share sensitive financial or identity information without verification.'
                '</span></div>',
                unsafe_allow_html=True
            )




# =========================================================

# =========================================================
# ADVANCED ANALYTICS DASHBOARD
# =========================================================

st.markdown(
    '<div style="margin-top:35px;margin-bottom:15px;">'
    '<h2 style="margin-bottom:4px;">📈 Advanced Analytics Dashboard</h2>'
    '<p style="color:#64748b;font-size:14px;">'
    'Overview of JobGuard AI prediction performance and risk distribution.'
    '</p>'
    '</div>',
    unsafe_allow_html=True
)

analytics_df = get_prediction_history()

if not analytics_df.empty:

    total_predictions = len(analytics_df)

    real_count = int(
        analytics_df["prediction"]
        .str.lower()
        .str.contains("real", na=False)
        .sum()
    )

    fake_count = int(
        analytics_df["prediction"]
        .str.lower()
        .str.contains("fake", na=False)
        .sum()
    )

    low_risk_count = int(
        (analytics_df["risk_level"].str.lower() == "low risk").sum()
    )

    medium_risk_count = int(
        (analytics_df["risk_level"].str.lower() == "medium risk").sum()
    )

    high_risk_count = int(
        (analytics_df["risk_level"].str.lower() == "high risk").sum()
    )

    avg_credibility = round(
        analytics_df["credibility_score"].mean(),
        2
    )

    # KPI Cards
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "📊 Total Predictions",
            total_predictions
        )

    with col2:
        st.metric(
            "🟢 Real Jobs",
            real_count
        )

    with col3:
        st.metric(
            "🔴 Fake Jobs",
            fake_count
        )

    with col4:
        st.metric(
            "⚠️ High Risk",
            high_risk_count
        )

    with col5:
        st.metric(
            "🎯 Avg. Credibility",
            f"{avg_credibility}/100"
        )

    st.divider()

    # =========================================================
    # RESPONSIVE PLOTLY CHARTS
    # =========================================================

    import plotly.express as px

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        st.markdown("### 🟢 Real vs 🔴 Fake Jobs")

        prediction_chart = pd.DataFrame({
            "Prediction": ["Fake Job", "Real Job"],
            "Count": [fake_count, real_count]
        })

        fig_prediction = px.bar(
            prediction_chart,
            x="Prediction",
            y="Count",
            text="Count"
        )

        fig_prediction.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>"
        )

        fig_prediction.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title=None,
            yaxis_title="Number of Jobs",
            yaxis=dict(
                dtick=1,
                rangemode="tozero"
            ),
            showlegend=False
        )

        st.plotly_chart(
            fig_prediction,
            use_container_width=True,
            config={
                "responsive": True,
                "displayModeBar": True
            }
        )

    with chart_col2:

        st.markdown("### ⚠️ Risk Level Distribution")

        risk_chart = pd.DataFrame({
            "Risk Level": [
                "High Risk",
                "Low Risk",
                "Medium Risk"
            ],
            "Count": [
                high_risk_count,
                low_risk_count,
                medium_risk_count
            ]
        })

        fig_risk = px.bar(
            risk_chart,
            x="Risk Level",
            y="Count",
            text="Count"
        )

        fig_risk.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>"
        )

        fig_risk.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title=None,
            yaxis_title="Number of Predictions",
            yaxis=dict(
                dtick=1,
                rangemode="tozero"
            ),
            showlegend=False
        )

        st.plotly_chart(
            fig_risk,
            use_container_width=True,
            config={
                "responsive": True,
                "displayModeBar": True
            }
        )

    # =========================================================
    # SAFETY ANALYTICS DASHBOARD
    # =========================================================
    st.divider()
    st.markdown("### 🛡️ Safety Analytics")
    st.caption(
        "Rule-based warning statistics for saved job analyses. "
        "Older records without safety data are excluded where required."
    )

    safety_available = analytics_df[
        analytics_df["independent_safety_score"].notna()
    ].copy()

    payment_records = int(
        (pd.to_numeric(
            analytics_df["payment_flag_count"], errors="coerce"
        ).fillna(0) > 0).sum()
    )

    high_caution_records = int(
        analytics_df["safety_level"]
        .fillna("")
        .str.lower()
        .eq("high caution")
        .sum()
    )

    critical_records = int(
        (pd.to_numeric(
            analytics_df["critical_flag_count"], errors="coerce"
        ).fillna(0) > 0).sum()
    )

    mismatch_records = analytics_df[
        analytics_df["prediction"]
        .fillna("")
        .str.lower()
        .str.contains("real", na=False)
        &
        (
            analytics_df["safety_level"]
            .fillna("")
            .str.lower()
            .eq("high caution")
        )
    ]

    safety_col1, safety_col2, safety_col3, safety_col4 = st.columns(4)

    with safety_col1:
        st.metric("💰 Payment-Flagged Analyses", payment_records)

    with safety_col2:
        st.metric("🚨 High Caution Analyses", high_caution_records)

    with safety_col3:
        st.metric("⚠️ Analyses with Critical Flags", critical_records)

    with safety_col4:
        st.metric("🔎 Real vs High-Caution Mismatch", len(mismatch_records))

    if not safety_available.empty:
        safety_available["independent_safety_score"] = pd.to_numeric(
            safety_available["independent_safety_score"],
            errors="coerce"
        )
        safety_available = safety_available.dropna(
            subset=["independent_safety_score"]
        )

        if not safety_available.empty:
            safety_chart = pd.DataFrame({
                "Safety Band": [
                    "0–39 (High Caution)",
                    "40–79 (Moderate)",
                    "80–100 (Fewer Warnings)"
                ],
                "Count": [
                    int((safety_available["independent_safety_score"] < 40).sum()),
                    int((
                        safety_available["independent_safety_score"].between(
                            40, 79.999
                        )
                    ).sum()),
                    int((
                        safety_available["independent_safety_score"] >= 80
                    ).sum())
                ]
            })

            st.markdown("#### Independent Safety Score Distribution")

            fig_safety = px.bar(
                safety_chart,
                x="Safety Band",
                y="Count",
                text="Count"
            )
            fig_safety.update_traces(textposition="outside")
            fig_safety.update_layout(
                height=330,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title=None,
                yaxis_title="Saved Analyses",
                showlegend=False
            )
            st.plotly_chart(
                fig_safety,
                use_container_width=True,
                config={"responsive": True, "displayModeBar": True}
            )
    else:
        st.info(
            "Safety score analytics will appear after new analyses "
            "have been saved with Safety Analytics data."
        )

    if not mismatch_records.empty:
        st.markdown("#### ML vs Safety Warning Mismatches")
        mismatch_display = mismatch_records[
            [
                "id",
                "prediction",
                "risk_level",
                "independent_safety_score",
                "safety_level",
                "payment_flag_count",
                "critical_flag_count",
                "created_at"
            ]
        ].copy()

        st.dataframe(
            mismatch_display,
            use_container_width=True,
            hide_index=True
        )
        st.caption(
            "These records were classified as Real Job by the model but "
            "received a High Caution rule-based safety result. "
            "This mismatch is a review signal, not proof of fraud."
        )
    else:
        st.info(
            "No saved Real Job / High Caution mismatches were found."
        )

    # Additional statistics
    st.markdown("### 📌 Analytics Summary")

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:
        real_percentage = round(
            (real_count / total_predictions) * 100,
            2
        )
        st.info(
            f"🟢 Real Job Percentage: **{real_percentage}%**"
        )

    with summary_col2:
        fake_percentage = round(
            (fake_count / total_predictions) * 100,
            2
        )
        st.warning(
            f"🔴 Fake Job Percentage: **{fake_percentage}%**"
        )

    with summary_col3:
        st.success(
            f"🎯 Average Credibility: **{avg_credibility}/100**"
        )

else:

    st.info(
        "📊 Analytics will appear after prediction history is available."
    )


# =========================================================
# JOBGUARD AI SAFETY CHATBOT
# =========================================================


def jobguard_chatbot_reply(question, context):
    q = (question or "").strip().lower()

    if not q:
        return "Please enter a question about this job advertisement."

    prediction = context.get("prediction", "Unknown")
    fake_probability = context.get("fake_probability")
    credibility_score = context.get("credibility_score")
    safety_score = context.get("safety_score")
    safety_level = context.get("safety_level", "Unknown")
    red_flags = context.get("red_flags", [])
    recommendations = context.get("recommendations", [])

    flag_names = [
        str(flag.get("category", "Potential risk"))
        + ": " + str(flag.get("message", ""))
        for flag in red_flags
        if isinstance(flag, dict)
    ]

    # Payment and recruitment-fee questions
    payment_terms = [
        "pay", "payment", "fee", "registration fee",
        "refundable", "deposit", "money", "rupees",
        "recruitment charge", "joining charge",
        "पैसे", "फी"
    ]

    if any(term in q for term in payment_terms):
        return (
            "**Safety advice: Do not pay the registration fee yet.**\n\n"
            "An upfront recruitment fee or a promise that the fee is "
            "refundable is a warning sign. Independently verify the "
            "employer using contact details from its official website. "
            "Do not rely only on a recruiter's message or link."
        )

    # Sensitive information questions
    sensitive_terms = [
        "aadhaar", "aadhar", "pan card", "pan number",
        "otp", "bank account", "bank details",
        "password", "personal information", "identity proof"
    ]

    if any(term in q for term in sensitive_terms):
        return (
            "**Safety advice: Never share an OTP or password with a recruiter.**\n\n"
            "Do not send Aadhaar, PAN or bank details to an unverified "
            "person. Provide sensitive documents only when genuinely "
            "necessary, after verifying the employer independently, "
            "and through a secure official process."
        )

    # Credibility score: answer specifically
    if "credibility" in q:
        if credibility_score is not None:
            return (
                f"**Credibility Score: {float(credibility_score):.2f}/100**\n\n"
                "A higher score indicates a lower estimated fake-job "
                "risk according to this model. It does not prove that "
                "the employer is genuine."
            )
        return "The credibility score is not available for this analysis."

    # Fake probability
    if "probability" in q or "fake percentage" in q:
        if fake_probability is not None:
            return (
                f"**Estimated fake-job probability: "
                f"{float(fake_probability) * 100:.2f}%**\n\n"
                "This is a model estimate, not proof of fraud."
            )

    # Safety score and level
    if "safety score" in q or "safety level" in q:
        score_text = (
            f"{float(safety_score):.1f}/100"
            if safety_score is not None else "Not available"
        )
        return (
            f"**Safety Score:** {score_text}\n\n"
            f"**Safety Level:** {safety_level}\n\n"
            "This score reflects configured warning indicators. "
            "It cannot independently verify an employer."
        )

    # Red flags
    if any(word in q for word in [
        "red flag", "warning", "suspicious", "scam", "fraud",
        "धोका"
    ]):
        if flag_names:
            return (
                "**Detected warning signs:**\n\n"
                + "\n".join(f"- {flag}" for flag in flag_names)
                + "\n\nVerify the employer independently. These indicators "
                "are warnings, not conclusive proof of fraud."
            )
        return (
            "No configured red flags were detected. This does not "
            "guarantee that the job or employer is safe."
        )

    # Explanation questions
    if any(word in q for word in [
        "why", "reason", "explain", "कशामुळे"
    ]):
        if flag_names:
            return (
                f"JobGuard AI predicted **{prediction}**.\n\n"
                "**Detected warning indicators:**\n"
                + "\n".join(f"- {flag}" for flag in flag_names)
                + "\n\nThese indicators are warnings, not conclusive proof."
            )
        return (
            f"JobGuard AI predicted **{prediction}**. No configured "
            "red flags were detected in the analyzed text. This does "
            "not guarantee that the job is genuine."
        )

    # Recommended next steps
    if any(word in q for word in [
        "what should", "next step", "recommend", "what do i do",
        "काय करावे"
    ]):
        if recommendations:
            return (
                "**Suggested next steps:**\n\n"
                + "\n".join(f"- {item}" for item in recommendations)
            )
        return (
            "Verify the employer through its official website. Do not "
            "pay recruitment fees or share OTPs with an unverified recruiter."
        )

    # Is the job genuine or safe?
    if any(word in q for word in [
        "safe", "genuine", "real job", "legitimate", "खरी नोकरी"
    ]):
        return (
            f"The model prediction is **{prediction}**, but this alone "
            "cannot confirm that the employer is genuine. Review the "
            "scores, red flags and verification results."
        )

    return (
        "I can explain your job analysis. Try asking:\n\n"
        "- What is the credibility score?\n"
        "- Explain the safety score.\n"
        "- What are the red flags?\n"
        "- Should I pay the registration fee?\n"
        "- Should I share my Aadhaar, PAN or OTP?"
    )



# Display the chatbot only after a job has been analyzed.
chat_context = st.session_state.get("jobguard_chat_context")

if chat_context:
    st.divider()
    st.markdown("## 🤖 JobGuard AI Safety Chatbot")
    st.caption(
        "Ask questions about your latest analysis. "
        "Answers use the saved analysis and rule-based responses; "
        "they do not independently verify an employer."
    )

    st.info(
        f"Latest analysis: **{chat_context.get('prediction', 'Unknown')}** | "
        f"Credibility: **{chat_context.get('credibility_score', 0):.2f}/100** | "
        f"Safety score: **{chat_context.get('safety_score', 0):.1f}/100**"
    )

    if "jobguard_chat_history" not in st.session_state:
        st.session_state["jobguard_chat_history"] = []

    for message in st.session_state["jobguard_chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    with st.form("jobguard_chat_form", clear_on_submit=True):
        user_question = st.text_input(
            "Your question",
            placeholder="e.g. Why is this job suspicious?"
        )
        send_question = st.form_submit_button("Send")

    if send_question:
        if user_question.strip():
            st.session_state["jobguard_chat_history"].append({
                "role": "user",
                "content": user_question.strip()
            })

            answer = jobguard_chatbot_reply(
                user_question,
                chat_context
            )

            st.session_state["jobguard_chat_history"].append({
                "role": "assistant",
                "content": answer
            })

            st.rerun()
        else:
            st.warning("Please enter a question first.")

st.divider()

# PREDICTION HISTORY DASHBOARD
# =========================================================

st.markdown(
    '<div style="margin-top:35px;margin-bottom:15px;">'
    '<h2 style="margin-bottom:4px;">📊 Advanced Prediction History</h2>'
    '<p style="color:#64748b;font-size:14px;">'
    'Search and filter your previous job scam detection results.'
    '</p>'
    '</div>',
    unsafe_allow_html=True
)

history_df = get_prediction_history()

if not history_df.empty:

    # Search and prediction filter
    search_col, filter_col = st.columns([2, 1])

    with search_col:
        history_search = st.text_input(
            "🔍 Search Prediction History",
            placeholder="Search by prediction, risk level, date or ID...",
            key="history_search"
        )

    with filter_col:
        prediction_filter = st.selectbox(
            "🎯 Filter by Prediction",
            ["All Predictions", "Real Job", "Fake Job"],
            key="history_prediction_filter"
        )

    # Date Range Filter
    date_col1, date_col2 = st.columns(2)

    history_dates = (
        pd.to_datetime(
            history_df["created_at"], errors="coerce", format="mixed", utc=True
        )
        .dt.tz_convert("Asia/Kolkata")
        .dropna()
    )

    if not history_dates.empty:
        min_date = history_dates.min().date()
        max_date = history_dates.max().date()

        with date_col1:
            start_date = st.date_input(
                "📅 Start Date",
                value=min_date,
                min_value=min_date,
                max_value=max_date,
                key="history_start_date"
            )

        with date_col2:
            end_date = st.date_input(
                "📅 End Date",
                value=max_date,
                min_value=min_date,
                max_value=max_date,
                key="history_end_date"
            )
    else:
        start_date = None
        end_date = None

    filtered_history = history_df.copy()

    # Risk Level Filter
    risk_filter = st.selectbox(
        "⚠️ Filter by Risk Level",
        ["All Risk Levels", "Low Risk", "Medium Risk", "High Risk"],
        key="history_risk_filter"
    )

    # Apply Date Range Filter
    if start_date is not None and end_date is not None:
        if start_date > end_date:
            st.warning("Start Date cannot be after End Date.")
            filtered_history = filtered_history.iloc[0:0]
        else:
            history_created_dates = (
                pd.to_datetime(
                    filtered_history["created_at"],
                    errors="coerce",
                    format="mixed",
                    utc=True
                )
                .dt.tz_convert("Asia/Kolkata")
                .dt.date
            )

            filtered_history = filtered_history[
                history_created_dates.between(start_date, end_date)
            ]

    # Apply Risk Level Filter
    if risk_filter != "All Risk Levels":
        filtered_history = filtered_history[
            filtered_history["risk_level"].str.lower()
            == risk_filter.lower()
        ]

    # Real/Fake filter
    if prediction_filter != "All Predictions":
        filtered_history = filtered_history[
            filtered_history["prediction"].str.lower()
            == prediction_filter.lower()
        ]

    # Search across displayed history fields
    if history_search.strip():
        search_text = history_search.strip().lower()

        search_columns = [
            "id",
            "prediction",
            "risk_level",
            "created_at"
        ]

        search_mask = filtered_history[search_columns].astype(str).apply(
            lambda column: column.str.lower().str.contains(
                search_text,
                regex=False,
                na=False
            )
        ).any(axis=1)

        filtered_history = filtered_history[search_mask]

    # Sorting Options
    sort_option = st.selectbox(
        "↕️ Sort Prediction History",
        [
            "Latest First",
            "Oldest First",
            "Highest Risk First",
            "Lowest Risk First"
        ],
        key="history_sort_option"
    )

    # Apply sorting
    if sort_option == "Latest First":
        filtered_history = filtered_history.sort_values(
            "created_at", ascending=False
        )
    elif sort_option == "Oldest First":
        filtered_history = filtered_history.sort_values(
            "created_at", ascending=True
        )
    elif sort_option == "Highest Risk First":
        risk_order = {"High": 3, "Medium": 2, "Low": 1}
        filtered_history["_risk_sort"] = (
            filtered_history["risk_level"].str.replace(
                " Risk", "", regex=False
            ).map(risk_order).fillna(0)
        )
        filtered_history = filtered_history.sort_values(
            "_risk_sort", ascending=False
        ).drop(columns=["_risk_sort"])
    elif sort_option == "Lowest Risk First":
        risk_order = {"High": 3, "Medium": 2, "Low": 1}
        filtered_history["_risk_sort"] = (
            filtered_history["risk_level"].str.replace(
                " Risk", "", regex=False
            ).map(risk_order).fillna(0)
        )
        filtered_history = filtered_history.sort_values(
            "_risk_sort", ascending=True
        ).drop(columns=["_risk_sort"])

    # CSV Export
    csv_data = filtered_history.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="📥 Export Filtered History to CSV",
        data=csv_data,
        file_name="JobGuard_AI_Prediction_History.csv",
        mime="text/csv",
        key="history_csv_export"
    )

    st.caption(
        f"Showing {len(filtered_history)} of {len(history_df)} records"
    )

    if not filtered_history.empty:

        history_display = filtered_history.copy()

        history_display["fake_probability"] = (
            history_display["fake_probability"] * 100
        ).round(2).astype(str) + "%"

        history_display["credibility_score"] = (
            history_display["credibility_score"]
        ).round(2).astype(str) + "/100"

        history_display["created_at"] = (
            pd.to_datetime(
                history_display["created_at"],
                format="mixed",
                utc=True
            )
            .dt.tz_convert("Asia/Kolkata")
            .dt.strftime("%d %b %Y, %I:%M %p")
        )

        history_display = history_display.rename(columns={
            "id": "ID",
            "prediction": "Prediction",
            "fake_probability": "Fake Probability",
            "credibility_score": "Credibility Score",
            "risk_level": "Risk Level",
            "created_at": "Date & Time"
        })

        st.dataframe(
            history_display,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No records match your search or selected filter.")

else:
    st.info("No prediction history available yet.")

# FOOTER
# =========================================================

st.divider()

st.caption(
    "🛡️ JobGuard AI | "
    "Machine Learning + NLP + Explainable AI | "
    "MCA Project"
)
