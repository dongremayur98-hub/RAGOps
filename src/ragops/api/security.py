"""Who is calling, and may they (M5.2): bearer tokens become an AccessContext.

Every route except /health, /ready and /auth/token depends on one of ViewerAccess,
EditorAccess or AdminAccess. The token names the user; the user's role, groups and active
flag are read from the database on every request, so changes apply at once.
"""

from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer

from ragops.auth.access import AccessContext
from ragops.auth.tokens import InvalidTokenError, decode_access_token

# auto_error=False: a missing token raises our own error, so it gets our error shape.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token", auto_error=False)


class NotAuthenticatedError(Exception):
    """No valid login: answered with 401. The message is shown to users."""


class PermissionDeniedError(Exception):
    """Logged in, but the role or permission does not allow this: 403."""


# The caller's AccessContext from the bearer token, or NotAuthenticatedError.
def current_access(
    request: Request, token: Annotated[str | None, Depends(oauth2_scheme)]
) -> AccessContext:
    service = request.app.state.service
    if not token:
        raise NotAuthenticatedError("Log in first.")
    try:
        claims = decode_access_token(token, service.settings.jwt_secret.get_secret_value())
    except InvalidTokenError as error:
        raise NotAuthenticatedError("Your login is not valid or has expired; log in again.") from (
            error
        )
    user = service.users.get(claims.tenant_id, claims.user_id)
    if user is None or not user.is_active:
        raise NotAuthenticatedError("Your login is not valid or has expired; log in again.")
    access = AccessContext(
        tenant_id=user.tenant_id,
        user_id=user.id,
        role=user.role,
        group_ids=frozenset(user.group_ids),
    )
    request.state.access = access  # for the audit events of M5.4
    return access


# A dependency that lets the request through only for this role or a stronger one.
def require_role(minimum: str):
    def check(access: Annotated[AccessContext, Depends(current_access)]) -> AccessContext:
        if not access.has_role(minimum):
            raise PermissionDeniedError(f"This needs the {minimum} role.")
        return access

    return check


ViewerAccess = Annotated[AccessContext, Depends(require_role("viewer"))]
EditorAccess = Annotated[AccessContext, Depends(require_role("editor"))]
AdminAccess = Annotated[AccessContext, Depends(require_role("admin"))]
