"""Tests for ragops.db.users: users, roles and department groups, always inside one tenant."""

import pytest

from ragops.db.tables import DEFAULT_TENANT_ID, Tenant
from ragops.db.users import DuplicateNameError, UserNotFoundError, UserRepository

PASSWORD = "correct horse battery"


@pytest.fixture
def users(database_engine):
    return UserRepository(database_engine)


# A second tenant, for the checks that nothing crosses tenants.
@pytest.fixture
def other_tenant(database_engine):
    from sqlalchemy.orm import Session

    tenant_id = "00000000-0000-4000-8000-0000000000bb"
    with Session(database_engine) as session, session.begin():
        session.add(Tenant(id=tenant_id, slug="other", name="Other"))
    return tenant_id


def test_create_and_authenticate(users):
    created = users.create_user(DEFAULT_TENANT_ID, " Ana@Example.COM ", "Ana", "editor", PASSWORD)

    assert created.email == "ana@example.com"
    assert users.authenticate(DEFAULT_TENANT_ID, "ANA@example.com", PASSWORD).id == created.id
    assert users.authenticate(DEFAULT_TENANT_ID, "ana@example.com", "wrong password!") is None
    assert users.authenticate(DEFAULT_TENANT_ID, "nobody@example.com", PASSWORD) is None
    assert users.tenant_id_for_slug("default") == DEFAULT_TENANT_ID
    assert users.tenant_id_for_slug("missing") is None


def test_emails_are_unique_per_tenant_only(users, other_tenant):
    users.create_user(DEFAULT_TENANT_ID, "ana@example.com", "Ana", "viewer", None)

    with pytest.raises(DuplicateNameError):
        users.create_user(DEFAULT_TENANT_ID, "ANA@example.com", "Ana 2", "viewer", None)
    users.create_user(other_tenant, "ana@example.com", "Ana elsewhere", "viewer", None)
    assert users.authenticate(other_tenant, "ana@example.com", PASSWORD) is None  # no password


def test_an_inactive_user_cannot_log_in(users):
    user = users.create_user(DEFAULT_TENANT_ID, "ana@example.com", "Ana", "viewer", PASSWORD)

    updated = users.update_user(DEFAULT_TENANT_ID, user.id, role="editor", is_active=False)

    assert (updated.role, updated.is_active) == ("editor", False)
    assert users.authenticate(DEFAULT_TENANT_ID, "ana@example.com", PASSWORD) is None


def test_users_are_read_only_within_their_tenant(users, other_tenant):
    user = users.create_user(DEFAULT_TENANT_ID, "ana@example.com", "Ana", "viewer", None)

    assert users.get(other_tenant, user.id) is None
    assert users.list_users(other_tenant) == []
    with pytest.raises(UserNotFoundError):
        users.update_user(other_tenant, user.id, role="admin")


def test_groups_and_membership(users, other_tenant):
    user = users.create_user(DEFAULT_TENANT_ID, "ana@example.com", "Ana", "viewer", None)
    hr = users.create_group(DEFAULT_TENANT_ID, "HR")
    with pytest.raises(DuplicateNameError):
        users.create_group(DEFAULT_TENANT_ID, "HR")

    users.add_member(DEFAULT_TENANT_ID, hr.id, user.id)
    users.add_member(DEFAULT_TENANT_ID, hr.id, user.id)  # twice changes nothing

    assert users.get(DEFAULT_TENANT_ID, user.id).group_ids == [hr.id]
    assert users.list_groups(DEFAULT_TENANT_ID)[0].member_ids == [user.id]
    with pytest.raises(UserNotFoundError):
        users.add_member(other_tenant, hr.id, user.id)  # the group is not in that tenant
    users.remove_member(DEFAULT_TENANT_ID, hr.id, user.id)
    assert users.get(DEFAULT_TENANT_ID, user.id).group_ids == []
