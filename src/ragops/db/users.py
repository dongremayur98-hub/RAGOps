"""Users, their roles and their department groups (M5.2).

Emails are compared lowercase and are unique per tenant. Passwords are stored only as Argon2
hashes, and no method returns a hash. A user and a group can only be linked inside one tenant.
"""

import re
import uuid

from sqlalchemy import Engine, delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ragops.auth.passwords import hash_password, verify_password
from ragops.db.tables import ROLES, Group, Tenant, User, UserGroup, iso_utc, utc_now
from ragops.db.tenancy import tenant_scope
from ragops.models import GroupRecord, UserRecord

_TENANT_SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


class UserNotFoundError(LookupError):
    """No such user or group in this tenant. The message is shown to users."""


class DuplicateNameError(ValueError):
    """The email or group name is already taken in this tenant. The message is shown to users."""


# The email as stored and compared: trimmed and lowercase.
def normalize_email(email: str) -> str:
    return email.strip().lower()


def _user_record(user: User, group_ids: list[str]) -> UserRecord:
    return UserRecord(
        id=user.id,
        tenant_id=user.tenant_id,
        email=user.email,
        display_name=user.display_name,
        role=user.role,
        is_active=user.is_active,
        group_ids=sorted(group_ids),
        created_at=iso_utc(user.created_at),
    )


class UserRepository:
    """Creates, reads and changes users and groups, always within one tenant."""

    def __init__(self, engine: Engine):
        self.engine = engine

    # The tenant's id for its slug (such as "default"), or None.
    def tenant_id_for_slug(self, slug: str) -> str | None:
        with Session(self.engine) as session:
            return session.scalar(select(Tenant.id).where(Tenant.slug == slug))

    # Creates a tenant (an organization) and returns its id. The slug is what users type at
    # login: lowercase letters, digits and hyphens. A taken slug is a DuplicateNameError.
    def create_tenant(self, slug: str, name: str) -> str:
        if not _TENANT_SLUG.fullmatch(slug):
            raise ValueError("a tenant slug is 1-64 lowercase letters, digits and hyphens")
        tenant_id = str(uuid.uuid4())
        try:
            with Session(self.engine) as session, session.begin():
                session.add(Tenant(id=tenant_id, slug=slug, name=name.strip() or slug))
        except IntegrityError as error:
            raise DuplicateNameError(f"the tenant slug {slug!r} is taken") from error
        return tenant_id

    # Creates a user with a hashed password (None for a user who will sign in another way).
    def create_user(
        self,
        tenant_id: str,
        email: str,
        display_name: str,
        role: str,
        password: str | None,
    ) -> UserRecord:
        if role not in ROLES:
            raise ValueError(f"role must be one of {', '.join(ROLES)}")
        now = utc_now()
        user = User(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            email=normalize_email(email),
            display_name=display_name.strip() or normalize_email(email),
            role=role,
            password_hash=None if password is None else hash_password(password),
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        try:
            with tenant_scope(tenant_id), Session(self.engine) as session, session.begin():
                session.add(user)
                session.flush()
                return _user_record(user, [])
        except IntegrityError as error:
            raise DuplicateNameError("a user with this email already exists") from error

    # The user, if it exists in this tenant.
    def get(self, tenant_id: str, user_id: str) -> UserRecord | None:
        with tenant_scope(tenant_id), Session(self.engine) as session:
            user = session.scalar(
                select(User).where(User.id == user_id, User.tenant_id == tenant_id)
            )
            if user is None:
                return None
            return _user_record(user, self._group_ids(session, user_id))

    # Every user of the tenant, by email.
    def list_users(self, tenant_id: str) -> list[UserRecord]:
        with tenant_scope(tenant_id), Session(self.engine) as session:
            users = session.scalars(
                select(User).where(User.tenant_id == tenant_id).order_by(User.email)
            ).all()
            return [_user_record(user, self._group_ids(session, user.id)) for user in users]

    # The active user with this email and password, or None. A wrong email, a wrong password
    # and an inactive user all give None and take about the same time.
    def authenticate(self, tenant_id: str, email: str, password: str) -> UserRecord | None:
        with tenant_scope(tenant_id), Session(self.engine) as session:
            user = session.scalar(
                select(User).where(
                    User.tenant_id == tenant_id, User.email == normalize_email(email)
                )
            )
            password_hash = None if user is None else user.password_hash
            if not verify_password(password, password_hash) or not user.is_active:
                return None
            return _user_record(user, self._group_ids(session, user.id))

    # The id of the user with this email in the tenant, or None. Failed logins name the
    # account they tried in the audit log by this id, never by the email.
    def user_id_for_email(self, tenant_id: str, email: str) -> str | None:
        with tenant_scope(tenant_id), Session(self.engine) as session:
            return session.scalar(
                select(User.id).where(
                    User.tenant_id == tenant_id, User.email == normalize_email(email)
                )
            )

    # Changes a user's role and/or active flag; None leaves that field as it is.
    def update_user(
        self, tenant_id: str, user_id: str, role: str | None = None, is_active: bool | None = None
    ) -> UserRecord:
        if role is not None and role not in ROLES:
            raise ValueError(f"role must be one of {', '.join(ROLES)}")
        with tenant_scope(tenant_id), Session(self.engine) as session, session.begin():
            user = session.scalar(
                select(User).where(User.id == user_id, User.tenant_id == tenant_id)
            )
            if user is None:
                raise UserNotFoundError("that user does not exist")
            if role is not None:
                user.role = role
            if is_active is not None:
                user.is_active = is_active
            user.updated_at = utc_now()
            session.flush()
            return _user_record(user, self._group_ids(session, user_id))

    # Creates a department group.
    def create_group(self, tenant_id: str, name: str) -> GroupRecord:
        group = Group(id=str(uuid.uuid4()), tenant_id=tenant_id, name=name.strip())
        try:
            with tenant_scope(tenant_id), Session(self.engine) as session, session.begin():
                session.add(group)
                session.flush()
                return GroupRecord(id=group.id, tenant_id=tenant_id, name=group.name, member_ids=[])
        except IntegrityError as error:
            raise DuplicateNameError("a group with this name already exists") from error

    # Every group of the tenant, by name, with its members.
    def list_groups(self, tenant_id: str) -> list[GroupRecord]:
        with tenant_scope(tenant_id), Session(self.engine) as session:
            groups = session.scalars(
                select(Group).where(Group.tenant_id == tenant_id).order_by(Group.name)
            ).all()
            records = []
            for group in groups:
                member_ids = session.scalars(
                    select(UserGroup.user_id).where(UserGroup.group_id == group.id)
                ).all()
                records.append(
                    GroupRecord(
                        id=group.id,
                        tenant_id=tenant_id,
                        name=group.name,
                        member_ids=sorted(member_ids),
                    )
                )
            return records

    # Adds a user to a group; both must be in this tenant. Adding twice changes nothing.
    def add_member(self, tenant_id: str, group_id: str, user_id: str) -> None:
        with tenant_scope(tenant_id), Session(self.engine) as session, session.begin():
            self._check_in_tenant(session, tenant_id, group_id, user_id)
            existing = session.get(UserGroup, (user_id, group_id))
            if existing is None:
                session.add(UserGroup(user_id=user_id, group_id=group_id, tenant_id=tenant_id))

    # Removes a user from a group; removing a non-member changes nothing.
    def remove_member(self, tenant_id: str, group_id: str, user_id: str) -> None:
        with tenant_scope(tenant_id), Session(self.engine) as session, session.begin():
            self._check_in_tenant(session, tenant_id, group_id, user_id)
            session.execute(
                delete(UserGroup).where(
                    UserGroup.user_id == user_id, UserGroup.group_id == group_id
                )
            )

    # Raises UserNotFoundError unless both the group and the user belong to the tenant.
    @staticmethod
    def _check_in_tenant(session: Session, tenant_id: str, group_id: str, user_id: str) -> None:
        group = session.scalar(
            select(Group.id).where(Group.id == group_id, Group.tenant_id == tenant_id)
        )
        user = session.scalar(
            select(User.id).where(User.id == user_id, User.tenant_id == tenant_id)
        )
        if group is None or user is None:
            raise UserNotFoundError("that user or group does not exist")

    @staticmethod
    def _group_ids(session: Session, user_id: str) -> list[str]:
        return list(session.scalars(select(UserGroup.group_id).where(UserGroup.user_id == user_id)))
