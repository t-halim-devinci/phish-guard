# Security

## Automated checks
- **pip-audit** (CI job `dependency-audit`): checks every installed Python package
  against known vulnerabilities.
- **Gitleaks 8.30.1** (CI job `secret-scan`): scans the checked-out files for secrets
  (pinned release, checksum verified).
- **Dependabot** (`.github/dependabot.yml`): opens a PR every week when a Python package
  or a GitHub Action has an update.
- **detect-private-key** (pre-commit): blocks a commit that contains a private key.

## Accepted vulnerabilities
The CI ignores these IDs on purpose. Each one is reviewed, and its ignore is removed
as soon as a fixed version exists (Dependabot will propose it).

- **orjson 3.13.0**: PYSEC-2026-4403, PYSEC-2026-4404, PYSEC-2026-4405, PYSEC-2026-4406.
  No fixed version released yet. Only used by DVC (`pipeline` group): not installed
  in the API Docker image.
- **pillow 13.0.0**: CVE-2026-137940. No fixed version released yet. Only used by
  matplotlib for EDA plots (`pipeline` group): not installed in the API Docker image.

Last review: 31 December 2026.

## If a secret is committed
1. **Revoke or rotate it first** (new B2 application key, new Neon password).
   Deleting the file is not enough: the secret stays in the Git history.
2. Update everyone's `.env` with the new value.
3. Remove the secret from the code and commit.