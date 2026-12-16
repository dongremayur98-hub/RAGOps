"""Password hashing with Argon2 (pwdlib), as the FastAPI security tutorial does.

Argon2 is slow and memory-hungry on purpose, so a stolen hash is expensive to guess. A hash
holds its own salt and settings, so only the hash is stored.
"""

from pwdlib import PasswordHash

MIN_PASSWORD_LENGTH = 12

_password_hash = PasswordHash.recommended()
# Checked when the email is unknown, so a login takes as long whether or not the user exists
# and the timing can't reveal which emails have accounts.
_DUMMY_HASH = _password_hash.hash("not-a-real-password-just-for-timing")


class WeakPasswordError(ValueError):
    """The password is too short. The message is shown to users."""


# Hashes a new password, after checking its length.
def hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise WeakPasswordError(f"a password needs at least {MIN_PASSWORD_LENGTH} characters")
    return _password_hash.hash(password)


# True when the password matches the hash. With no hash (unknown user, or a user without a
# password), a dummy hash is checked anyway, and the answer is False.
def verify_password(password: str, password_hash: str | None) -> bool:
    if password_hash is None:
        _password_hash.verify(password, _DUMMY_HASH)
        return False
    return _password_hash.verify(password, password_hash)
