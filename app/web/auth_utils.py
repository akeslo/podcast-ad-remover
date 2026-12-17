import bcrypt
import ipaddress
import secrets
import string
from typing import Optional

def hash_password(password: str) -> str:
    """Hash a password using bcrypt."""
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against its hash."""
    try:
        return bcrypt.checkpw(password.encode('utf-8'), password_hash.encode('utf-8'))
    except Exception:
        return False

def generate_secure_password(length: int = 16) -> str:
    """Generate a secure random password."""
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*"
    # Ensure at least one of each type
    password = [
        secrets.choice(string.ascii_lowercase),
        secrets.choice(string.ascii_uppercase),
        secrets.choice(string.digits),
        secrets.choice("!@#$%^&*")
    ]
    # Fill the rest
    password += [secrets.choice(alphabet) for _ in range(length - 4)]
    # Shuffle
    secrets.SystemRandom().shuffle(password)
    return ''.join(password)

def generate_feed_token() -> str:
    """Generate a random bearer token for RSS feed access.

    URL-safe is a hard requirement: the token is carried as a query-string
    parameter in feed URLs handed to podcast clients.
    """
    return secrets.token_urlsafe(32)

#: The only address the own-episode upload answers on.
HOME_HOST = "pods.akeslo.home"


def is_home_request(request) -> bool:
    """True when a request came through the home address, not the public one.

    Cloudflare adds CF-Connecting-IP to everything it forwards. The Host check
    covers the rest. X-Forwarded-Host is ignored: any caller can set it.
    """
    if "cf-connecting-ip" in request.headers:
        return False
    hosts = request.headers.getlist("host")
    return len(hosts) == 1 and hosts[0].lower().split(":")[0] == HOME_HOST


def get_client_ip(request, trust_proxy_headers: bool = False) -> str:
    """Extract client IP from request, considering proxies.

    Proxy headers (CF-Connecting-IP, X-Forwarded-For, X-Real-IP) are only
    honored when `trust_proxy_headers` is True. They are ordinary request
    headers any direct client can set, and this value feeds both the global
    IP allowlist and login rate-limiting, so trusting them unconditionally
    lets a direct (non-proxied) caller spoof an allowlisted IP or bypass
    lockout entirely. Callers pass `settings.TRUST_PROXY_HEADERS`.
    """
    if trust_proxy_headers:
        # Check for Cloudflare headers first
        if "CF-Connecting-IP" in request.headers:
            return request.headers["CF-Connecting-IP"]
        # Check for standard proxy headers
        if "X-Forwarded-For" in request.headers:
            return request.headers["X-Forwarded-For"].split(",")[0].strip()
        if "X-Real-IP" in request.headers:
            return request.headers["X-Real-IP"]
    # Fallback to direct client
    return request.client.host if request.client else "unknown"

def is_ip_allowed(ip: str, allowlist: Optional[str]) -> bool:
    """Check if IP is in the allowlist.

    Allowlist entries may be a bare IP or a CIDR range (e.g. 192.168.1.0/24).
    """
    if not allowlist or not allowlist.strip():
        return True  # No allowlist means all IPs allowed

    try:
        candidate = ipaddress.ip_address(ip)
    except ValueError:
        return False

    entries = [e.strip() for e in allowlist.split(",") if e.strip()]
    for entry in entries:
        try:
            if "/" in entry:
                network = ipaddress.ip_network(entry, strict=False)
                if candidate in network:
                    return True
            else:
                if candidate == ipaddress.ip_address(entry):
                    return True
        except ValueError:
            continue
    return False
