"""Generate the verified 36-question pilot benchmark CSV grounded in selected official docs."""

from __future__ import annotations

import csv
from pathlib import Path

PILOT_ROWS = [
    # --- PYTHON (6: 2 General, 2 Direct Factual, 2 Complex) ---
    (
        "P001", "General",
        "What is an exception in Python, and how does it differ from a syntax error?",
        "Python", "Errors and Exceptions",
        "A syntax error is a parsing error detected before execution when code violates Python grammar, whereas an exception is an error detected during execution of syntactically valid code that can be handled with try/except.",
        "https://docs.python.org/3/tutorial/errors.html",
    ),
    (
        "P002", "General",
        "What is the purpose of a coroutine in Python asyncio, and what happens if you simply call it without awaiting or scheduling it?",
        "Python", "Coroutines and Tasks",
        "Coroutines declared with async/await are the preferred way to write asyncio applications. Simply calling a coroutine function returns a coroutine object without scheduling or executing it; it must be awaited or run via asyncio.run() or asyncio.create_task().",
        "https://docs.python.org/3/library/asyncio-task.html",
    ),
    (
        "P003", "Direct Factual",
        "Which Python built-in function returns the number of items in an object such as a list or string?",
        "Python", "Built-in Functions",
        "The built-in len(s) function returns the length (number of items) of an object such as a sequence or collection.",
        "https://docs.python.org/3/library/functions.html",
    ),
    (
        "P004", "Direct Factual",
        "In the Python re module, what is the difference between re.match() and re.search()?",
        "Python", "re — Regular expression operations",
        "re.match() checks for a match only at the beginning of the string, whereas re.search() scans through the entire string looking for the first location where the regular expression pattern produces a match.",
        "https://docs.python.org/3/library/re.html",
    ),
    (
        "P005", "Complex",
        "How do Python with statements and try/except blocks work together to safely read a file that might not exist or might raise an error?",
        "Python", "Input and Output; Errors and Exceptions",
        "Using the with keyword when opening a file ensures the file is properly closed after its suite finishes even if an exception is raised. Wrapping the file open/read logic inside try/except (such as catching OSError or FileNotFoundError) handles missing files or I/O failures gracefully while still guaranteeing cleanup.",
        "https://docs.python.org/3/tutorial/inputoutput.html",
    ),
    (
        "P006", "Complex",
        "How do asyncio.create_task() and await work together to run multiple coroutines concurrently in Python, and how does TaskGroup differ?",
        "Python", "Coroutines and Tasks",
        "Calling asyncio.create_task() wraps a coroutine in a Task and schedules it to run concurrently on the event loop, allowing multiple tasks to be awaited together. Starting in Python 3.11, asyncio.TaskGroup provides structured concurrency by waiting for all tasks in the group and propagating exceptions while canceling remaining tasks if one fails.",
        "https://docs.python.org/3/library/asyncio-task.html",
    ),

    # --- POSTGRESQL (6: 1 General, 3 Direct Factual, 2 Complex) ---
    (
        "P007", "General",
        "What is a database index in PostgreSQL, and what general trade-off comes with using indexes?",
        "PostgreSQL", "Indexes Introduction",
        "An index allows the PostgreSQL database server to find and retrieve specific rows much faster than scanning the entire table, but indexes also add write and storage overhead to the database system as a whole.",
        "https://www.postgresql.org/docs/current/indexes-intro.html",
    ),
    (
        "P008", "Direct Factual",
        "Which index type does PostgreSQL CREATE INDEX create by default, and what keyword selects a different index type?",
        "PostgreSQL", "Index Types",
        "By default, CREATE INDEX creates a B-tree index. Other index types (such as Hash, GiST, SP-GiST, GIN, or BRIN) are selected using the USING keyword followed by the index type name.",
        "https://www.postgresql.org/docs/current/indexes-types.html",
    ),
    (
        "P009", "Direct Factual",
        "In PostgreSQL transaction isolation, how many distinct isolation levels are internally implemented, and how does Read Uncommitted behave?",
        "PostgreSQL", "Transaction Isolation",
        "Although SQL defines four isolation levels, PostgreSQL internally implements only three distinct isolation levels: Read Uncommitted behaves identically to Read Committed in PostgreSQL due to its MVCC architecture.",
        "https://www.postgresql.org/docs/current/transaction-iso.html",
    ),
    (
        "P010", "Direct Factual",
        "In PostgreSQL, how does a UNIQUE constraint behave when multiple rows contain NULL values by default?",
        "PostgreSQL", "Constraints",
        "By default, NULL values are not considered equal in a UNIQUE constraint, so multiple rows can contain NULL in the constrained column(s) unless NULLS NOT DISTINCT is specified.",
        "https://www.postgresql.org/docs/current/ddl-constraints.html",
    ),
    (
        "P011", "Complex",
        "How do PostgreSQL primary keys, foreign keys, and check constraints work together to enforce data integrity across related tables?",
        "PostgreSQL", "Constraints",
        "A primary key uniquely identifies each row and enforces both uniqueness and NOT NULL. A foreign key ensures referential integrity by requiring values in a referencing table to match existing primary or unique key values in a referenced table. Check constraints enforce custom Boolean conditions on column values, and any insert or update violating these rules raises an error.",
        "https://www.postgresql.org/docs/current/ddl-constraints.html",
    ),
    (
        "P012", "Complex",
        "Compare PostgreSQL Repeatable Read and Serializable isolation levels in terms of allowed anomalies and application retry requirements.",
        "PostgreSQL", "Transaction Isolation",
        "PostgreSQL Repeatable Read prevents dirty reads, nonrepeatable reads, and phantom reads, but still permits serialization anomalies. Serializable prevents all four anomalies by ensuring concurrent transactions behave consistently with some serial order, and both levels can fail with serialization errors requiring applications to retry transactions.",
        "https://www.postgresql.org/docs/current/transaction-iso.html",
    ),

    # --- GIT (6: 2 General, 2 Direct Factual, 2 Complex) ---
    (
        "P013", "General",
        "What is the purpose of git branch in Git development workflows?",
        "Git", "git-branch",
        "git branch lets developers list, create, or delete branches (movable pointers to commits), enabling isolated parallel lines of development without altering other branches.",
        "https://git-scm.com/docs/git-branch",
    ),
    (
        "P014", "General",
        "What is the difference between git merge and git rebase at a high level?",
        "Git", "git-merge; git-rebase",
        "git merge joins two or more branch histories together (often creating a merge commit with two parent commits), whereas git rebase transplants a series of commits onto a different base commit, creating new commits with linear history.",
        "https://git-scm.com/docs/git-rebase",
    ),
    (
        "P015", "Direct Factual",
        "What is the default mode of git reset when no mode flag is given, and what does it change versus leave unchanged?",
        "Git", "git-reset",
        "The default mode is --mixed. It moves HEAD to the specified commit and resets the index (staging area) to match that commit, while leaving the working tree unchanged.",
        "https://git-scm.com/docs/git-reset",
    ),
    (
        "P016", "Direct Factual",
        "In git reset --soft <commit>, what happens to HEAD, the index, and the working directory?",
        "Git", "git-reset",
        "git reset --soft moves the current branch HEAD to <commit> without touching the index file or the working tree, leaving all changes since <commit> staged for commit.",
        "https://git-scm.com/docs/git-reset",
    ),
    (
        "P017", "Complex",
        "How does git merge handle a fast-forward situation versus diverged histories with conflicting edits on the same lines?",
        "Git", "git-merge",
        "When the current branch is an ancestor of the merged branch, Git can fast-forward the branch pointer without a new merge commit. When histories have diverged and both modify the same lines, Git performs a three-way merge, pauses on conflicts, writes conflict markers into the files, and requires the user to resolve them and commit (or run git merge --abort).",
        "https://git-scm.com/docs/git-merge",
    ),
    (
        "P018", "Complex",
        "What happens when a conflict occurs during git rebase, and what commands can a developer use to proceed, skip, or cancel?",
        "Git", "git-rebase",
        "If a merge conflict occurs while replaying a commit during git rebase, Git stops at the first problematic commit and leaves conflict markers in the working tree. The developer can resolve the conflict, stage the changes with git add, and run git rebase --continue, skip that commit with git rebase --skip, or cancel and restore the original branch with git rebase --abort.",
        "https://git-scm.com/docs/git-rebase",
    ),

    # --- FASTAPI (6: 1 General, 3 Direct Factual, 2 Complex) ---
    (
        "P019", "General",
        "What is Dependency Injection in FastAPI, and why is it useful in API development?",
        "FastAPI", "Dependencies",
        "Dependency Injection allows path operation functions to declare required dependencies (via Depends) so FastAPI automatically resolves and injects them. It helps share repeated logic, reuse database connections, and enforce security or authentication cleanly.",
        "https://fastapi.tiangolo.com/tutorial/dependencies/",
    ),
    (
        "P020", "Direct Factual",
        "In FastAPI, how do you restrict a path parameter to a fixed set of predefined allowed values?",
        "FastAPI", "Path Parameters",
        "You declare a Python Enum (or StrEnum) subclass defining the allowed values and use that Enum class as the type annotation for the path parameter.",
        "https://fastapi.tiangolo.com/tutorial/path-params/",
    ),
    (
        "P021", "Direct Factual",
        "In FastAPI, why must a fixed path route like /users/me be declared before a parameterized route like /users/{user_id}?",
        "FastAPI", "Path Parameters",
        "Because path operations are evaluated in declaration order; if /users/{user_id} comes first, a request to /users/me would match {user_id} with value 'me' instead of reaching /users/me.",
        "https://fastapi.tiangolo.com/tutorial/path-params/",
    ),
    (
        "P022", "Direct Factual",
        "How does FastAPI distinguish a query parameter from a path parameter when both appear in a path operation function signature?",
        "FastAPI", "Query Parameters",
        "Function parameters that are declared in the path string are treated as path parameters, whereas other singular-type function parameters not in the path are automatically interpreted as query parameters.",
        "https://fastapi.tiangolo.com/tutorial/query-params/",
    ),
    (
        "P023", "Complex",
        "How does FastAPI simultaneously handle path parameters, query parameters, and a Pydantic BaseModel request body in a single endpoint?",
        "FastAPI", "Request Body; Path Parameters; Query Parameters",
        "FastAPI matches parameters declared in the route path as path parameters, parameters typed as Pydantic BaseModel subclasses as JSON request body data (validating and parsing them), and remaining singular parameters not in the path as query parameters.",
        "https://fastapi.tiangolo.com/tutorial/body/",
    ),
    (
        "P024", "Complex",
        "How do FastAPI sub-dependencies and Depends() caching within a single request work when multiple dependencies share a common dependency?",
        "FastAPI", "Dependencies",
        "Dependencies in FastAPI can themselves declare Depends() on sub-dependencies forming a dependency graph. By default (use_cache=True), if the same dependency is requested multiple times during a single request, FastAPI executes it once and caches the result for that request unless use_cache=False is specified.",
        "https://fastapi.tiangolo.com/tutorial/dependencies/",
    ),

    # --- DOCKER (6: 2 General, 2 Direct Factual, 2 Complex) ---
    (
        "P025", "General",
        "What is the difference between a Docker image and a Docker container?",
        "Docker", "Docker Overview",
        "A Docker image is a read-only template with instructions and dependencies for creating a container, while a container is a runnable, isolated instance of an image.",
        "https://docs.docker.com/get-started/docker-overview/",
    ),
    (
        "P026", "General",
        "What are Docker volumes, and why are they preferred over bind mounts for persisting container data?",
        "Docker", "Volumes",
        "Volumes are persistent data stores created and managed by Docker on the host. They are preferred over bind mounts because they are independent of the host directory structure/OS, easier to back up or migrate, work on Linux and Windows containers, and can be safely shared across containers.",
        "https://docs.docker.com/engine/storage/volumes/",
    ),
    (
        "P027", "Direct Factual",
        "Which network is a Docker container attached to by default on Linux if no --network option is passed?",
        "Docker", "Networking Overview",
        "When a container is run without the --network option, it connects to Docker Engine's default built-in bridge network ('default bridge').",
        "https://docs.docker.com/engine/network/",
    ),
    (
        "P028", "Direct Factual",
        "In the Docker Compose application model, what is the difference between configs and secrets?",
        "Docker", "Compose Application Model",
        "Both configs and secrets mount configuration data into containers like files, but secrets are specifically intended for sensitive data that must not be exposed without security considerations.",
        "https://docs.docker.com/compose/intro/compose-application-model/",
    ),
    (
        "P029", "Complex",
        "How does Docker handle pre-populating an empty named volume versus mounting a non-empty volume into a container directory that already has files?",
        "Docker", "Volumes",
        "If you start a container with a new/empty volume and the container image already has files at the mount target directory, Docker copies the container directory contents into the new volume. However, if you mount a non-empty volume (or a bind mount) over a non-empty container directory, the container's existing files are obscured by the mounted volume contents.",
        "https://docs.docker.com/engine/storage/volumes/",
    ),
    (
        "P030", "Complex",
        "Compare Docker default bridge networking with user-defined bridge networks in terms of container communication and DNS resolution, and explain how Compose uses networks and volumes.",
        "Docker", "Networking Overview; Compose Application Model",
        "Containers on the default bridge network can communicate by IP unless legacy links are used and lack automatic DNS name resolution between containers, whereas user-defined bridge networks provide better isolation and automatic DNS resolution by container/service name. In Docker Compose, services connect via Compose-managed networks for name-based communication and persist shared state across restarts using Compose volumes.",
        "https://docs.docker.com/engine/network/",
    ),

    # --- REDIS (6: 1 General, 3 Direct Factual, 2 Complex) ---
    (
        "P031", "General",
        "What are Redis hashes, and what kinds of data are they commonly used to represent?",
        "Redis", "Redis Hashes",
        "Redis hashes are record types structured as collections of field-value pairs, commonly used to represent basic objects (such as user profiles or session data) and store counters.",
        "https://redis.io/docs/latest/develop/data-types/hashes/",
    ),
    (
        "P032", "Direct Factual",
        "In the Redis SET command, what do the NX, XX, and KEEPTTL options do?",
        "Redis", "SET Command",
        "NX sets the key only if it does not already exist; XX sets the key only if it already exists; KEEPTTL retains the time to live previously associated with the key instead of discarding it.",
        "https://redis.io/docs/latest/commands/set/",
    ),
    (
        "P033", "Direct Factual",
        "In the Redis EXPIRE command, what do the GT and LT options do?",
        "Redis", "EXPIRE Command",
        "GT sets the expiry only when the new expiry is greater than the current one, while LT sets the expiry only when the new expiry is less than the current one (a non-volatile key is treated as having infinite TTL).",
        "https://redis.io/docs/latest/commands/expire/",
    ),
    (
        "P034", "Direct Factual",
        "What four core commands center around Redis transactions?",
        "Redis", "Redis Transactions",
        "Redis transactions are centered around MULTI, EXEC, DISCARD, and WATCH.",
        "https://redis.io/docs/latest/develop/using-commands/transactions/",
    ),
    (
        "P035", "Complex",
        "How do Redis WATCH, MULTI, and EXEC work together to implement optimistic locking (check-and-set), and what happens if a watched key is modified before EXEC?",
        "Redis", "Redis Transactions",
        "WATCH monitors one or more keys for modifications before a MULTI/EXEC block. If any watched key is modified by another client before EXEC is called, the entire transaction is aborted and EXEC returns a Null reply (failing the transaction) rather than executing the queued commands.",
        "https://redis.io/docs/latest/develop/using-commands/transactions/",
    ),
    (
        "P036", "Complex",
        "How do Redis SET/EXPIRE expiration rules handle overwriting a key with SET versus updating a key with INCR or HSET?",
        "Redis", "SET Command; EXPIRE Command",
        "Calling SET on a key clears/removes its existing TTL unless KEEPTTL (or a new expiry option) is specified. By contrast, commands that modify a key value in place without replacing the whole key—such as INCR, LPUSH, or HSET—preserve the existing timeout.",
        "https://redis.io/docs/latest/commands/expire/",
    ),
]


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "benchmarks" / "pilot_questions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "question_id",
            "category",
            "question",
            "source_document",
            "source_section",
            "reference_answer",
            "source_url",
        ])
        writer.writerows(PILOT_ROWS)
    print(f"Wrote {len(PILOT_ROWS)} pilot questions to {out_path}")


if __name__ == "__main__":
    main()
