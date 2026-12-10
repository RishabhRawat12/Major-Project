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

    # --- PostgreSQL Official Documentation ---
    DocSource("pg_constraints", "PostgreSQL", "Constraints", "https://www.postgresql.org/docs/current/ddl-constraints.html"),
    DocSource("pg_createtable", "PostgreSQL", "CREATE TABLE", "https://www.postgresql.org/docs/current/sql-createtable.html"),
    DocSource("pg_indexes", "PostgreSQL", "Indexes Introduction", "https://www.postgresql.org/docs/current/indexes-intro.html"),
    DocSource("pg_index_types", "PostgreSQL", "Index Types", "https://www.postgresql.org/docs/current/indexes-types.html"),
    DocSource("pg_tx_iso", "PostgreSQL", "Transaction Isolation", "https://www.postgresql.org/docs/current/transaction-iso.html"),

    # --- Git Official Documentation ---
    DocSource("git_commit", "Git", "git-commit", "https://git-scm.com/docs/git-commit"),
    DocSource("git_branch", "Git", "git-branch", "https://git-scm.com/docs/git-branch"),
    DocSource("git_merge", "Git", "git-merge", "https://git-scm.com/docs/git-merge"),
    DocSource("git_log", "Git", "git-log", "https://git-scm.com/docs/git-log"),
    DocSource("git_reset", "Git", "git-reset", "https://git-scm.com/docs/git-reset"),
    DocSource("git_rebase", "Git", "git-rebase", "https://git-scm.com/docs/git-rebase"),

    # --- FastAPI Official Documentation ---
    DocSource("fastapi_first", "FastAPI", "First Steps", "https://fastapi.tiangolo.com/tutorial/first-steps/"),
    DocSource("fastapi_path", "FastAPI", "Path Parameters", "https://fastapi.tiangolo.com/tutorial/path-params/"),
    DocSource("fastapi_query", "FastAPI", "Query Parameters", "https://fastapi.tiangolo.com/tutorial/query-params/"),
    DocSource("fastapi_body", "FastAPI", "Request Body", "https://fastapi.tiangolo.com/tutorial/body/"),
    DocSource("fastapi_deps", "FastAPI", "Dependencies", "https://fastapi.tiangolo.com/tutorial/dependencies/"),

    # --- Docker Official Documentation ---
    DocSource("docker_intro", "Docker", "Docker Overview", "https://docs.docker.com/get-started/docker-overview/"),
    DocSource("docker_volumes", "Docker", "Volumes", "https://docs.docker.com/engine/storage/volumes/"),
    DocSource("docker_network", "Docker", "Networking Overview", "https://docs.docker.com/engine/network/"),
    DocSource("docker_compose", "Docker", "Compose Application Model", "https://docs.docker.com/compose/intro/compose-application-model/"),

    # --- Redis Official Documentation ---
    DocSource("redis_types", "Redis", "Redis Data Types", "https://redis.io/docs/latest/develop/data-types/"),
    DocSource("redis_hashes", "Redis", "Redis Hashes", "https://redis.io/docs/latest/develop/data-types/hashes/"),
    DocSource("redis_set", "Redis", "SET Command", "https://redis.io/docs/latest/commands/set/"),
    DocSource("redis_expire", "Redis", "EXPIRE Command", "https://redis.io/docs/latest/commands/expire/"),
    DocSource("redis_tx", "Redis", "Redis Transactions", "https://redis.io/docs/latest/develop/using-commands/transactions/"),
]
