"""Who is asking, and what they may do: the AccessContext (M5.2, required everywhere in M5.3).

The API builds one per request from the token and the database; scripts on the server use
operator_access(). Retrieval and every document read take it as a required argument, so code
that forgets to authorize does not run.
"""

from dataclasses import dataclass

from ragops.db.tables import DEFAULT_TENANT_ID, ROLES

# The user id scripts and the local tools act as. They run on the server, so they act as an
# admin of the default tenant; they are not a login.
OPERATOR_USER_ID = "00000000-0000-4000-8000-000000000002"


@dataclass(frozen=True)
class AccessContext:
    """The caller: tenant, user, role, and the ids of the groups (departments) they are in."""

    tenant_id: str
    user_id: str
    role: str
    group_ids: frozenset[str] = frozenset()

    # True when the caller's role is this one or a stronger one (viewer < editor < admin).
    def has_role(self, minimum: str) -> bool:
        return ROLES.index(self.role) >= ROLES.index(minimum)


class PermissionDeniedError(Exception):
    """Logged in, but the role or the document's permissions do not allow this (403). The
    message is shown to users."""


# The access of scripts and local tools on the server: an admin of the default tenant.
def operator_access() -> AccessContext:
    return AccessContext(tenant_id=DEFAULT_TENANT_ID, user_id=OPERATOR_USER_ID, role="admin")
