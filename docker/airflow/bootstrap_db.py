"""Create the Airflow role and database on the shared PostgreSQL server if missing.

Runs before `airflow db migrate`. It is idempotent, so it also works on an
existing volume where the init scripts never ran.
"""

from __future__ import annotations

import os
import sys

import psycopg
from psycopg import sql


def main() -> int:
    host = os.environ.get("POSTGRES_HOST", "postgres")
    port = int(os.environ.get("POSTGRES_PORT_INTERNAL", "5432"))
    admin_user = os.environ["POSTGRES_USER"]
    admin_password = os.environ["POSTGRES_PASSWORD"]
    role = os.environ["AIRFLOW_DB_USER"]
    role_password = os.environ["AIRFLOW_DB_PASSWORD"]
    database = os.environ["AIRFLOW_DB_NAME"]

    with (
        psycopg.connect(
            host=host,
            port=port,
            dbname="postgres",
            user=admin_user,
            password=admin_password,
            autocommit=True,
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
        if cur.fetchone() is None:
            cur.execute(
                sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                    sql.Identifier(role), sql.Literal(role_password)
                )
            )
            print(f"created role {role}")
        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (database,))
        if cur.fetchone() is None:
            cur.execute(
                sql.SQL("CREATE DATABASE {} OWNER {}").format(
                    sql.Identifier(database), sql.Identifier(role)
                )
            )
            print(f"created database {database}")
    print("airflow database ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
