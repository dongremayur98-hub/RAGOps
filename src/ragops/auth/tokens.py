"""Access tokens: signed JWTs (PyJWT) for development logins (M5.2).

A token says only who the caller is (user id "sub", tenant id "tid") and when it expires. It
carries no role: the server reads the role from the database on every request, so a role
change or a deactivated user takes effect at once. The algorithm is pinned to HS256 when
decoding, so a token can't choose its own algorithm ("none", or a different key type).
Signed is not encrypted: anyone holding a token can read it, so it holds nothing secret.

OIDC can replace this later: only the code that turns a request into a user changes.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt

ALGORITHM = "HS256"
MIN_SECRET_BYTES = 32
REQUIRED_CLAIMS = ["sub", "tid", "exp", "iat"]


class InvalidTokenError(Exception):
    """The token is missing, malformed, tampered with or expired."""


@dataclass(frozen=True)
class TokenClaims:
    """Who a valid token says the caller is."""

    user_id: str
    tenant_id: str


# A signed token for this user, valid for the given number of minutes from now.
def create_access_token(
    user_id: str, tenant_id: str, secret: str, minutes: int, now: datetime | None = None
) -> str:
    issued_at = now or datetime.now(UTC)
    claims = {
        "sub": user_id,
        "tid": tenant_id,
        "iat": issued_at,
        "exp": issued_at + timedelta(minutes=minutes),
    }
    return jwt.encode(claims, secret, algorithm=ALGORITHM)


# Checks the signature, the algorithm, the expiry and that every claim is there, and returns
# the claims; anything wrong raises InvalidTokenError, with no detail for the caller.
def decode_access_token(token: str, secret: str) -> TokenClaims:
    try:
        claims = jwt.decode(
            token, secret, algorithms=[ALGORITHM], options={"require": REQUIRED_CLAIMS}
        )
    except jwt.InvalidTokenError as error:
        raise InvalidTokenError("the token is not valid") from error
    if not isinstance(claims["sub"], str) or not isinstance(claims["tid"], str):
        raise InvalidTokenError("the token is not valid")
    return TokenClaims(user_id=claims["sub"], tenant_id=claims["tid"])
