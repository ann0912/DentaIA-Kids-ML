"""Server-to-server Bearer token authentication."""
import secrets
from fastapi import HTTPException, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

_bearer = HTTPBearer()


def verify_token(credentials: HTTPAuthorizationCredentials = Security(_bearer)) -> str:
    from .config import API_SECRET_KEY
    if not API_SECRET_KEY:
        raise HTTPException(503, detail="API key not configured on server")
    if not secrets.compare_digest(credentials.credentials, API_SECRET_KEY):
        raise HTTPException(401, detail="Invalid credentials")
    return credentials.credentials
