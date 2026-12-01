"""The CI workflow can only run on GitHub, so these tests read it as text and pin the rules that must not slip."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def text() -> str:
    assert WORKFLOW.exists(), "the workflow file .github/workflows/ci.yml is missing"
    return WORKFLOW.read_text(encoding="utf-8")


def job(name: str) -> str:
    """The lines of one job: from its id up to the next job id (two spaces of indent) or the end of the file."""
    match = re.search(rf"^  {name}:\n(.*?)(?=^  [a-z][a-z-]*:\n|\Z)", text(), re.DOTALL | re.MULTILINE)
    assert match, f"the job {name} is missing"
    return match.group(1)


def step(job_text: str, containing: str) -> str:
    """The whole step (from its "- name:" or "- uses:" line to the next one) that contains the given text."""
    for block in re.split(r"(?m)^      - (?=name:|uses:)", job_text):
        if containing in block:
            return block
    raise AssertionError(f"no step contains {containing}")


def test_it_runs_on_pull_requests_and_on_pushes_to_main_only():
    workflow = text()

    assert re.search(r"^on:\n(?:  .*\n)*?  pull_request:", workflow, re.MULTILINE)
    assert re.search(r"^  push:\n    branches: \[main\]", workflow, re.MULTILINE)
    assert "pull_request_target" not in workflow
    assert "workflow_dispatch" not in workflow


def test_the_token_is_read_only_and_no_secret_is_used():
    workflow = text()

    assert re.search(r"^permissions:\n  contents: read\n", workflow, re.MULTILINE)
    assert "secrets." not in workflow
    assert "RADARSENSE_UPLOAD_TOKEN" not in workflow


def test_a_newer_push_cancels_an_older_run_but_never_on_main():
    workflow = text()

    assert "concurrency:" in workflow
    assert "cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}" in workflow


def test_the_three_jobs_exist():
    for name in ("python", "docker", "android"):
        job(name)


def test_the_python_job_runs_ruff_and_all_tests_with_cpu_pytorch_and_no_data_folder():
    python = job("python")

    assert "ruff check ." in python
    assert re.search(r"^\s+run: python -m pytest -q$", python, re.MULTILINE)
    assert "requirements-ci.txt" in python
    assert "data/" not in python and "RADARSENSE_" not in python
    ci_requirements = (ROOT / "requirements-ci.txt").read_text(encoding="utf-8")
    assert "download.pytorch.org/whl/cpu" in ci_requirements and "cu128" not in ci_requirements


def test_the_python_job_has_a_time_limit_so_a_hang_cannot_burn_hours():
    assert "timeout-minutes:" in job("python")


def test_the_docker_job_builds_both_images_checks_the_api_and_always_cleans_up():
    docker = job("docker")

    assert "docker compose build" in docker
    assert "docker compose up -d --wait api" in docker
    assert re.search(r"if: always\(\)\n\s+run: docker compose down -v", docker)
    assert "RADARSENSE_DATA_DIR" not in docker


def test_a_failing_android_unit_test_fails_the_job_but_lint_is_only_advisory():
    android = job("android")

    assert "testDebugUnitTest assembleDebug" in android
    assert re.search(r"lintDebug\n\s+continue-on-error: true", android)
    unit_test_step = step(android, "testDebugUnitTest")
    assert "continue-on-error" not in unit_test_step


def test_the_android_job_keeps_the_apk_and_the_lint_report():
    android = job("android")

    assert "path: android/app/build/outputs/apk/debug/*.apk" in android
    assert "path: android/app/build/reports/lint-results-debug.html" in android


def test_the_android_job_uses_the_java_version_that_gradle_asks_for():
    daemon = (ROOT / "android" / "gradle" / "gradle-daemon-jvm.properties").read_text(encoding="utf-8")
    wanted = re.search(r"^toolchainVersion=(\d+)$", daemon, re.MULTILINE).group(1)

    assert f'java-version: "{wanted}"' in job("android")


def test_the_data_folder_is_ignored_whether_it_is_a_folder_or_a_link():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert "/data" in ignored
