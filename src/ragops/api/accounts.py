"""Login, the current user, and user and group management (M5.2).

Only admins manage users and groups, and only within their own tenant. An admin can't change
their own role or deactivate themselves, so a tenant can't lose its last admin by accident.
"""

from typing import Annotated

from fastapi import APIRouter, Form, Request

from ragops.api.schemas import GroupIn, GroupOut, TokenOut, UserIn, UserOut, UserUpdate
from ragops.api.security import AdminAccess, NotAuthenticatedError, ViewerAccess
from ragops.auth.tokens import create_access_token

router = APIRouter()


class SelfChangeError(ValueError):
    """An admin tried to change their own role or active flag. Shown to users."""


# Logs in with an email and password (form fields, as OAuth2's password flow sends them) in
# a tenant, "default" unless given. Every failure gives the same answer.
@router.post("/auth/token", response_model=TokenOut)
def login(
    request: Request,
    username: Annotated[str, Form(max_length=320)],
    password: Annotated[str, Form(max_length=200)],
    tenant: Annotated[str, Form(max_length=64)] = "default",
):
    service = request.app.state.service
    failure = NotAuthenticatedError("Incorrect email or password.")
    tenant_id = service.users.tenant_id_for_slug(tenant)
    if tenant_id is None:
        service.users.authenticate("", username, password)  # same time as a real check
        raise failure
    user = service.users.authenticate(tenant_id, username, password)
    if user is None:
        raise failure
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
    return UserOut.model_validate(user)


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(request: Request, user_id: str, body: UserUpdate, access: AdminAccess):
    if user_id == access.user_id:
        raise SelfChangeError("You can't change your own role or deactivate yourself.")
    user = request.app.state.service.users.update_user(
        access.tenant_id, user_id, role=body.role, is_active=body.is_active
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
    return GroupOut.model_validate(group)


@router.put("/groups/{group_id}/members/{user_id}", status_code=204)
def add_member(request: Request, group_id: str, user_id: str, access: AdminAccess):
    request.app.state.service.users.add_member(access.tenant_id, group_id, user_id)


@router.delete("/groups/{group_id}/members/{user_id}", status_code=204)
def remove_member(request: Request, group_id: str, user_id: str, access: AdminAccess):
    request.app.state.service.users.remove_member(access.tenant_id, group_id, user_id)
