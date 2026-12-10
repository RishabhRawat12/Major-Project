"""Curated catalog of selected official documentation sections.

We intentionally fetch ONLY selected official pages (rather than crawling entire
documentation websites) so the knowledge base remains clean, inspectable, and
well-suited for a 4 GB RAM CPU-only environment.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DocSource:
    doc_id: str
    source_document: str
    source_section: str
    url: str
    max_chars: int = 80000


OFFICIAL_DOC_SOURCES: list[DocSource] = [
    # --- Python Official Documentation ---
    DocSource("py_controlflow", "Python", "More Control Flow Tools", "https://docs.python.org/3/tutorial/controlflow.html"),
    DocSource("py_datastructures", "Python", "Data Structures", "https://docs.python.org/3/tutorial/datastructures.html"),
    DocSource("py_io", "Python", "Input and Output", "https://docs.python.org/3/tutorial/inputoutput.html"),
    DocSource("py_errors", "Python", "Errors and Exceptions", "https://docs.python.org/3/tutorial/errors.html"),
    DocSource("py_builtins", "Python", "Built-in Functions", "https://docs.python.org/3/library/functions.html"),
    DocSource("py_re", "Python", "re — Regular expression operations", "https://docs.python.org/3/library/re.html"),
    DocSource("py_asyncio", "Python", "asyncio — Asynchronous I/O", "https://docs.python.org/3/library/asyncio.html"),
    DocSource("py_asyncio_task", "Python", "Coroutines and Tasks", "https://docs.python.org/3/library/asyncio-task.html"),
    DocSource("py_whatsnew_314", "Python", "What's New In Python 3.14", "https://docs.python.org/3/whatsnew/3.14.html", max_chars=45000),
    DocSource("py_whatsnew_315", "Python", "What's New In Python 3.15", "https://docs.python.org/3/whatsnew/3.15.html", max_chars=45000),

    # --- PostgreSQL Official Documentation ---
    DocSource("pg_constraints", "PostgreSQL", "Constraints", "https://www.postgresql.org/docs/current/ddl-constraints.html"),
    DocSource("pg_createtable", "PostgreSQL", "CREATE TABLE", "https://www.postgresql.org/docs/current/sql-createtable.html"),
    DocSource("pg_indexes", "PostgreSQL", "Indexes Introduction", "https://www.postgresql.org/docs/current/indexes-intro.html"),
    DocSource("pg_index_types", "PostgreSQL", "Index Types", "https://www.postgresql.org/docs/current/indexes-types.html"),
    DocSource("pg_tx_iso", "PostgreSQL", "Transaction Isolation", "https://www.postgresql.org/docs/current/transaction-iso.html"),
    DocSource("pg_release_18", "PostgreSQL", "Release 18 Notes", "https://www.postgresql.org/docs/current/release-18.html", max_chars=45000),

    # --- Git Official Documentation ---
    DocSource("git_commit", "Git", "git-commit", "https://git-scm.com/docs/git-commit"),
    DocSource("git_branch", "Git", "git-branch", "https://git-scm.com/docs/git-branch"),
    DocSource("git_merge", "Git", "git-merge", "https://git-scm.com/docs/git-merge"),
    DocSource("git_log", "Git", "git-log", "https://git-scm.com/docs/git-log"),
    DocSource("git_reset", "Git", "git-reset", "https://git-scm.com/docs/git-reset"),
    DocSource("git_rebase", "Git", "git-rebase", "https://git-scm.com/docs/git-rebase"),
    DocSource("git_worktree", "Git", "git-worktree", "https://git-scm.com/docs/git-worktree"),

    # --- FastAPI Official Documentation ---
    DocSource("fastapi_first", "FastAPI", "First Steps", "https://fastapi.tiangolo.com/tutorial/first-steps/"),
    DocSource("fastapi_path", "FastAPI", "Path Parameters", "https://fastapi.tiangolo.com/tutorial/path-params/"),
    DocSource("fastapi_query", "FastAPI", "Query Parameters", "https://fastapi.tiangolo.com/tutorial/query-params/"),
    DocSource("fastapi_body", "FastAPI", "Request Body", "https://fastapi.tiangolo.com/tutorial/body/"),
    DocSource("fastapi_deps", "FastAPI", "Dependencies", "https://fastapi.tiangolo.com/tutorial/dependencies/"),
    DocSource("fastapi_releases", "FastAPI", "Release Notes (Latest)", "https://fastapi.tiangolo.com/release-notes/", max_chars=45000),

    # --- Docker Official Documentation ---
    DocSource("docker_intro", "Docker", "Docker Overview", "https://docs.docker.com/get-started/docker-overview/"),
    DocSource("docker_volumes", "Docker", "Volumes", "https://docs.docker.com/engine/storage/volumes/"),
    DocSource("docker_network", "Docker", "Networking Overview", "https://docs.docker.com/engine/network/"),
    DocSource("docker_compose", "Docker", "Compose Application Model", "https://docs.docker.com/compose/intro/compose-application-model/"),
    DocSource("docker_compose_services", "Docker", "Compose Services Reference", "https://docs.docker.com/reference/compose-file/services/", max_chars=55000),

    # --- Redis Official Documentation ---
    DocSource("redis_types", "Redis", "Redis Data Types", "https://redis.io/docs/latest/develop/data-types/"),
    DocSource("redis_hashes", "Redis", "Redis Hashes", "https://redis.io/docs/latest/develop/data-types/hashes/", max_chars=60000),
    DocSource("redis_set", "Redis", "SET Command", "https://redis.io/docs/latest/commands/set/"),
    DocSource("redis_expire", "Redis", "EXPIRE Command", "https://redis.io/docs/latest/commands/expire/"),
    DocSource("redis_hexpire", "Redis", "HEXPIRE Command", "https://redis.io/docs/latest/commands/hexpire/"),
    DocSource("redis_tx", "Redis", "Redis Transactions", "https://redis.io/docs/latest/develop/using-commands/transactions/"),
]
