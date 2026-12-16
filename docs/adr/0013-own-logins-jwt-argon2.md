# 0013. RAGOps keeps its own logins: Argon2 passwords and short-lived HS256 tokens

- **Status:** Accepted
- **Date:** 2026-12-16

## Context
Phase 5 needs to know who calls the API, so that retrieval can be limited to the documents that user may read (M5.3). The threat model ([threat-model.md](../threat-model.md), S1–S4 and E1) asks for: a check on every route but the probes and the login, roles decided on the server, a disabled user losing access at once, and no way to tell from a failed login which emails exist.

Facts checked on 2026-12-16:
- FastAPI documents `OAuth2PasswordBearer` with a password form for exactly this flow, and recommends PyJWT and pwdlib (Argon2).
- PyJWT `decode` takes the allowed algorithms as a list and can require claims; given `algorithms=["HS256"]` it refuses `none` and every other algorithm.
- There is no company identity provider to connect to: the project runs on one laptop, and P8 deploys a single container.

## Decision
- **Users, groups and memberships are tables** (`users`, `groups`, `user_groups`, migration 0004), each with `tenant_id`. An email is unique per tenant and stored in lowercase.
- **Passwords** are hashed with Argon2 through `pwdlib` (`PasswordHash.recommended()`), at least 12 characters. When the email is unknown, a dummy hash is still checked, so the time taken doesn't reveal which emails exist. Every failed login gets the same message.
- **Tokens** are JWTs signed with HS256 and `RAGOPS_JWT_SECRET` (at least 32 characters; the API refuses to start without it). They hold only `sub` (user id), `tid` (tenant id), `iat` and `exp`, and last `access_token_minutes` (30 by default). There is no refresh token: the page asks for a login again.
- **The role and groups are never in the token.** Each request reads the user row, so a changed role or a deactivated user applies at once (one primary-key lookup per request).
- **Roles:** viewer (read and ask) < editor (+ upload and delete) < admin (+ users and groups). Each route declares its minimum role with a FastAPI dependency.
- The first admin is created on the command line: `python -m ragops.auth create-user --email ... --role admin`.

## Alternatives considered
- **An external identity provider (OIDC: Auth0, Keycloak, Entra ID):** the right answer inside a company, but there is no provider here, and running Keycloak needs memory and Docker that this machine doesn't have. The `external_subject` column is kept for a later OIDC login.
- **Roles in the token:** saves the lookup, but a demoted or disabled user would keep their old rights until the token expires.
- **Server-side sessions:** easy to revoke, but a session store is one more thing to run; reading the user row already gives instant revocation.
- **RS256 (key pair):** useful when other services verify tokens; here only the API does.
- **bcrypt or passlib:** passlib is no longer maintained; Argon2 is the current recommendation and pwdlib wraps it.

## Consequences
- Every API call needs a token, so the page has a login form and keeps one client per browser session.
- One extra indexed query per request.
- Leaking `RAGOPS_JWT_SECRET` lets anyone sign in as anybody: it lives only in `.env` or the deployment's secret store, and changing it logs everyone out.
- Login attempts are not rate-limited until M5.4.

## Revisit when
- The platform is used inside a company with its own identity provider: add an OIDC login that maps the provider's subject to `users.external_subject`, and keep the tables.
- Another service must verify tokens: switch to RS256 with a published key.
