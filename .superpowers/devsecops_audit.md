# DevSecOps Pipeline — Honest Audit
Generated: 2026-11-29

## What `scripts/devsecops.ps1` actually does

| Step | What it does | What it does NOT do |
|---|---|---|
| **tests** | Runs `unittest discover -s tests` (144 tests) | Does not run integration tests against a live server; does not test HTTP endpoints end-to-end |
| **contract** | Validates `docs/openapi.json` is valid JSON and contains `/v1/analyze` and `/health/live` paths | Does not validate that actual API responses match the schema; no Pydantic/JSON Schema validation of live responses |
| **secrets** | Grep for `api_key\s*=\s*["'][^"']{8,}` in `src/**/*.py`, excluding lines with `getenv`/`environ`/`compare_digest` | Uses a simple regex, NOT a dedicated secret scanner; would miss base64-encoded secrets, env files, comments, non-Python files, git history |
| **deps** | Runs `pip-audit --requirement requirements_api.txt` if pip-audit is installed | pip-audit is NOT currently installed → step passes silently without scanning; does not check transitive dependencies |
| **docker-build** | Builds `dentaia-kids-api:ci` from Dockerfile | Does not scan the built image for CVEs |
| **docker-smoke** | Starts container, polls `/health/ready`, runs `bench_http.py` | Does not run inference validation; does not scan image layers; no SBOM generation |

## Current coverage gaps

1. **No image CVE scan**: Trivy or Grype would scan the Docker image for known CVEs in OS packages and Python deps. Currently absent.
2. **No dependency vulnerability scan**: pip-audit is not installed. `requirements_api.txt` deps (fastapi, uvicorn, torch, transformers, etc.) are not checked for known CVEs.
3. **No dedicated secret scanner**: gitleaks or truffleHog would scan git history and all file types. The current regex only covers Python source files and simple patterns.
4. **No schema validation of live responses**: The contract step only checks that the path exists in openapi.json, not that actual API responses conform to it.
5. **No SBOM**: No Software Bill of Materials is generated for reproducibility or supply chain auditing.
6. **No integration smoke test with real inference**: The docker-smoke step calls `bench_http.py` but does not assert that neural modules returned real (non-null) predictions.

## What production-grade would add (not implementing — no new installs authorized)

```
# Image CVE scan
trivy image dentaia-kids-api:latest --exit-code 1 --severity HIGH,CRITICAL

# Dependency vulnerabilities
pip install pip-audit
pip-audit -r requirements_api.txt

# Secret scanning across all files and git history
pip install gitleaks  # or use docker image: zricethezav/gitleaks
gitleaks detect --source . --exit-code 1

# Schema validation
# Validate live API response against openapi.json using schemathesis or openapi-core
```

## Verdict

Current pipeline is a **development-grade gate** (unit tests + basic static checks).
Adequate for a local prototype; insufficient for production deployment of a clinical-adjacent service.
Minimum additions before production: pip-audit + trivy image scan.
