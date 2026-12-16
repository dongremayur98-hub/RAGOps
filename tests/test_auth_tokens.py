"""Tests for ragops.auth.tokens and ragops.auth.passwords: signed logins and hashed passwords.
Threat model S2 and S3."""

from datetime import UTC, datetime, timedelta

import jwt
import pytest

from ragops.auth.passwords import WeakPasswordError, hash_password, verify_password
from ragops.auth.tokens import InvalidTokenError, create_access_token, decode_access_token

SECRET = "a-test-secret-that-is-long-enough-for-hs512-too-0123456789abcdef"
USER = "11111111-1111-4111-8111-111111111111"
TENANT = "00000000-0000-4000-8000-000000000001"


def test_a_token_names_its_user_and_tenant():
    token = create_access_token(USER, TENANT, SECRET, minutes=30)

    claims = decode_access_token(token, SECRET)

    assert (claims.user_id, claims.tenant_id) == (USER, TENANT)
    assert "role" not in jwt.decode(token, options={"verify_signature": False})


def test_an_expired_token_is_refused():
    issued = datetime.now(UTC) - timedelta(minutes=31)
    token = create_access_token(USER, TENANT, SECRET, minutes=30, now=issued)

    with pytest.raises(InvalidTokenError):
        decode_access_token(token, SECRET)


# Changing one claim (here: another user) breaks the signature.
def test_a_tampered_token_is_refused():
    header, payload, signature = create_access_token(USER, TENANT, SECRET, 30).split(".")
    other = create_access_token("22222222-2222-4222-8222-222222222222", TENANT, SECRET, 30)

    with pytest.raises(InvalidTokenError):
        decode_access_token(f"{header}.{other.split('.')[1]}.{signature}", SECRET)


def test_a_token_signed_with_another_secret_is_refused():
    token = create_access_token(USER, TENANT, "another-secret-that-is-long-enough-000", 30)

    with pytest.raises(InvalidTokenError):
        decode_access_token(token, SECRET)


# The algorithm is pinned: neither an unsigned token nor another algorithm is accepted, even
# with the right secret.
@pytest.mark.parametrize("algorithm", ["none", "HS512"])
def test_other_algorithms_are_refused(algorithm):
    now = datetime.now(UTC)
    claims = {"sub": USER, "tid": TENANT, "iat": now, "exp": now + timedelta(minutes=5)}
    key = None if algorithm == "none" else SECRET
    token = jwt.encode(claims, key, algorithm=algorithm)

    with pytest.raises(InvalidTokenError):
        decode_access_token(token, SECRET)


@pytest.mark.parametrize("missing", ["sub", "tid", "exp", "iat"])
def test_a_token_missing_a_claim_is_refused(missing):
    now = datetime.now(UTC)
    claims = {"sub": USER, "tid": TENANT, "iat": now, "exp": now + timedelta(minutes=5)}
    del claims[missing]

    with pytest.raises(InvalidTokenError):
        decode_access_token(jwt.encode(claims, SECRET, algorithm="HS256"), SECRET)


def test_garbage_is_refused():
    with pytest.raises(InvalidTokenError):
        decode_access_token("not.a.token", SECRET)


def test_passwords_are_hashed_and_checked():
    password_hash = hash_password("correct horse battery")

    assert password_hash.startswith("$argon2")
    assert verify_password("correct horse battery", password_hash)
    assert not verify_password("wrong horse battery", password_hash)
    assert not verify_password("anything", None)


def test_short_passwords_are_refused():
    with pytest.raises(WeakPasswordError, match="at least 12"):
        hash_password("short")
