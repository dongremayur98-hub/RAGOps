"""Login, the current user, user and group management (M5.2), and the audit log (M5.4).

Only admins manage users and groups, and only within their own tenant. An admin can't change
their own role or deactivate themselves, so a tenant can't lose its last admin by accident.
Logins (both outcomes) and every user and group change are audited; admins read the
tenant's audit log at GET /audit.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Form, Query, Request

from ragops.api.schemas import (
    AuditEventOut,
    GroupIn,
    GroupOut,
    TokenOut,
    UserIn,
    UserOut,
    UserUpdate,
)
from ragops.api.security import AdminAccess, NotAuthenticatedError, ViewerAccess
from ragops.auth.access import AccessContext
from ragops.auth.tokens import create_access_token
from ragops.db.users import normalize_email

logger = logging.getLogger(__name__)

router = APIRouter()


class SelfChangeError(ValueError):
    """An admin tried to change their own role or active flag. Shown to users."""


# Records an admin's change in the audit log.
def _audit(
    request: Request, access: AccessContext, action: str, kind: str, resource_id: str, **details
):
    request.app.state.service.audit.record(
        access.tenant_id,
        access.user_id,
        action,
        resource_type=kind,
        resource_id=resource_id,
        details=details,
    )


# Logs in with an email and password (form fields, as OAuth2's password flow sends them) in
# a tenant, "default" unless given. Every failure gives the same answer. Attempts per
# account are rate-limited, and each outcome is audited (the account by id, never by email).
@router.post("/auth/token", response_model=TokenOut)
def login(
    request: Request,
    username: Annotated[str, Form(max_length=320)],
    password: Annotated[str, Form(max_length=200)],
    tenant: Annotated[str, Form(max_length=64)] = "default",
):
    service = request.app.state.service
    request.app.state.rate_limiter.check(
        f"login:{tenant}:{normalize_email(username)}",
        service.settings.login_attempts_per_minute_per_account,
    )
    failure = NotAuthenticatedError("Incorrect email or password.")
    tenant_id = service.users.tenant_id_for_slug(tenant)
    if tenant_id is None:
        service.users.authenticate("", username, password)  # same time as a real check
        logger.warning("login refused for an unknown organization")  # no tenant to audit in
        raise failure
    user = service.users.authenticate(tenant_id, username, password)
    if user is None:
        service.audit.record(
            tenant_id,
            None,
            "login",
            outcome="failure",
            resource_type="user",
            resource_id=service.users.user_id_for_email(tenant_id, username),
        )
        raise failure
    service.audit.record(tenant_id, user.id, "login", resource_type="user", resource_id=user.id)
    minutes = service.settings.access_token_minutes
    token = create_access_token(
        user.id, user.tenant_id, service.settings.jwt_secret.get_secret_value(), minutes
    )
    return TokenOut(access_token=token, expires_in=minutes * 60)


@router.get("/me", response_model=UserOut)
def me(request: Request, access: ViewerAccess):
    return UserOut.model_validate(
        request.app.state.service.users.get(access.tenant_id, access.user_id)
    )


@router.get("/users", response_model=list[UserOut])
def list_users(request: Request, access: AdminAccess):
    users = request.app.state.service.users.list_users(access.tenant_id)
    return [UserOut.model_validate(user) for user in users]


@router.post("/users", status_code=201, response_model=UserOut)
def create_user(request: Request, body: UserIn, access: AdminAccess):
    user = request.app.state.service.users.create_user(
        access.tenant_id, body.email, body.display_name, body.role, body.password
    )
    _audit(request, access, "user.create", "user", user.id, role=user.role)
    return UserOut.model_validate(user)


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(request: Request, user_id: str, body: UserUpdate, access: AdminAccess):
    if user_id == access.user_id:
        raise SelfChangeError("You can't change your own role or deactivate yourself.")
    user = request.app.state.service.users.update_user(
        access.tenant_id, user_id, role=body.role, is_active=body.is_active
    )
    _audit(
        request, access, "user.update", "user", user.id, role=body.role, is_active=body.is_active
    )
    return UserOut.model_validate(user)


# Groups are listed for everyone in the tenant, so editors can see whom to share with.
@router.get("/groups", response_model=list[GroupOut])
def list_groups(request: Request, access: ViewerAccess):
    groups = request.app.state.service.users.list_groups(access.tenant_id)
    return [GroupOut.model_validate(group) for group in groups]


@router.post("/groups", status_code=201, response_model=GroupOut)
def create_group(request: Request, body: GroupIn, access: AdminAccess):
    group = request.app.state.service.users.create_group(access.tenant_id, body.name)
    _audit(request, access, "group.create", "group", group.id)
    return GroupOut.model_validate(group)


@router.put("/groups/{group_id}/members/{user_id}", status_code=204)
def add_member(request: Request, group_id: str, user_id: str, access: AdminAccess):
    request.app.state.service.users.add_member(access.tenant_id, group_id, user_id)
    _audit(request, access, "group.add_member", "group", group_id, user_id=user_id)


@router.delete("/groups/{group_id}/members/{user_id}", status_code=204)
def remove_member(request: Request, group_id: str, user_id: str, access: AdminAccess):
    request.app.state.service.users.remove_member(access.tenant_id, group_id, user_id)
    _audit(request, access, "group.remove_member", "group", group_id, user_id=user_id)


# The tenant's audit events, newest first; only one action's (such as "login") when given.
@router.get("/audit", response_model=list[AuditEventOut])
def list_audit_events(
    request: Request,
    access: AdminAccess,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    action: Annotated[str | None, Query(max_length=50)] = None,
):
    events = request.app.state.service.audit.list_events(access.tenant_id, limit, action)
    return [AuditEventOut.model_validate(event) for event in events]
