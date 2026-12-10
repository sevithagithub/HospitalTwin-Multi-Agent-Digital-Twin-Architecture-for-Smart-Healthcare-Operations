from datetime import datetime, timedelta, timezone
import base64, hashlib, hmac, json, secrets
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from .config import JWT_SECRET, ACCESS_TOKEN_MINUTES

bearer = HTTPBearer()

def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 120_000)
    return f"{salt.hex()}${digest.hex()}"

def _verify_password(password: str, encoded: str) -> bool:
    try:
        salt_hex, digest_hex = encoded.split("$")
        check = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 120_000).hex()
        return hmac.compare_digest(check, digest_hex)
    except Exception:
        return False

USERS = {
    "admin": {"password": _hash_password("admin123"), "role": "admin"},
    "doctor": {"password": _hash_password("doctor123"), "role": "doctor"},
    "pharmacist": {"password": _hash_password("pharm123"), "role": "pharmacist"},
    "nurse": {"password": _hash_password("nurse123"), "role": "nurse"},
    "patient": {"password": _hash_password("patient123"), "role": "patient"},
}

def authenticate(username, password):
    u = USERS.get(username)
    return u if u and _verify_password(password, u["password"]) else None

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))

def create_token(username, role):
    header = _b64(json.dumps({"alg":"HS256","typ":"JWT"}, separators=(",",":")).encode())
    payload = _b64(json.dumps({"sub":username,"role":role,"exp":int((datetime.now(timezone.utc)+timedelta(minutes=ACCESS_TOKEN_MINUTES)).timestamp())}, separators=(",",":")).encode())
    body = f"{header}.{payload}"
    sig = _b64(hmac.new(JWT_SECRET.encode(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"

def current_user(creds: HTTPAuthorizationCredentials = Depends(bearer)):
    try:
        h, p, s = creds.credentials.split(".")
        expected = _b64(hmac.new(JWT_SECRET.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(s, expected): raise ValueError
        payload = json.loads(_unb64(p))
        if int(payload["exp"]) < int(datetime.now(timezone.utc).timestamp()): raise ValueError
        return {"username": payload["sub"], "role": payload["role"]}
    except Exception:
        raise HTTPException(401, "Invalid or expired token")

def require_roles(*roles):
    def dep(user=Depends(current_user)):
        if user["role"] not in roles: raise HTTPException(403, "Insufficient role permissions")
        return user
    return dep
