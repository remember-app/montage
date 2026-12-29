"""Settle an order after its work is done, or cancel it when the work fails.

Money is nanodollars: one dollar is 1 000 000 000.
"""

import logging
from decimal import ROUND_CEILING, Decimal

import psycopg

log = logging.getLogger("integrations.charges")

NANOS = Decimal(1_000_000_000)


def _charge(conn: psycopg.Connection, job_id: int):
    return conn.execute(
        """
        select id, project_id, user_id, pay_from, maximum, estimate, markup, status
        from charges
        where job_id = %s
        for update
        """,
        (job_id,),
    ).fetchone()


def _release(conn: psycopg.Connection, row, amount: int) -> None:
    project_id, user_id, pay_from = row[1], row[2], row[3]
    if pay_from == "project" and project_id is not None:
        conn.execute(
            "update projects set hold = greatest(0, hold - %s) where id = %s", (amount, project_id)
        )
        return
    conn.execute("update users set hold = greatest(0, hold - %s) where id = %s", (amount, user_id))


def settle(conn: psycopg.Connection, job_id: int) -> None:
    row = _charge(conn, job_id)
    if row is None or row[7] != "quoted":
        return
    charge_id, project_id, user_id, pay_from, maximum, estimate, markup, _ = row
    [cost] = conn.execute(
        """
        select coalesce(sum((usage->>'costUsd')::numeric), 0)
        from ai_sessions
        where job_id = any (
            select job_id from charge_jobs where charge_id = %s
        )
        """,
        (charge_id,),
    ).fetchone()
    actual = int(
        (Decimal(cost) * (Decimal(1) + Decimal(markup) / 100) * NANOS).to_integral_value(
            rounding=ROUND_CEILING
        )
    )
    cap = int(maximum)
    if actual > cap:
        log.warning(
            "job %s actual %s exceeds maximum %s; charging the maximum", job_id, actual, cap
        )
        actual = cap
    _release(conn, row, cap)
    if pay_from == "project" and project_id is not None:
        conn.execute(
            "update projects set balance = balance - %s where id = %s", (actual, project_id)
        )
    else:
        conn.execute("update users set balance = balance - %s where id = %s", (actual, user_id))
    conn.execute(
        "update charges set status = 'charged', actual = %s, charged_at = now() where id = %s",
        (actual, charge_id),
    )
    log.info("job %s charged %s, estimate %s, maximum %s", job_id, actual, estimate, maximum)


def cancel(conn: psycopg.Connection, job_id: int) -> None:
    row = _charge(conn, job_id)
    if row is None or row[7] != "quoted":
        return
    charge_id, _, _, _, maximum, _, _, _ = row
    _release(conn, row, int(maximum))
    conn.execute("update charges set status = 'cancelled' where id = %s", (charge_id,))
    log.info("job %s charge cancelled, maximum %s", job_id, maximum)


if __name__ == "__main__":

    class Conn:
        def __init__(self, maximum=10_000_000, markup=0):
            self.row = None
            self.updates = []
            self.maximum = maximum
            self.markup = markup

        def execute(self, sql, args=()):
            if "from charges" in sql:
                self.row = (1, None, "user", "user", self.maximum, 5_000_000, self.markup, "quoted")
            elif "from ai_sessions" in sql:
                self.row = (Decimal("0.001"),)
            else:
                self.updates.append((sql, args))
                self.row = None
            return self

        def fetchone(self):
            return self.row

    conn = Conn()
    settle(conn, 7)
    assert (
        "update charges set status = 'charged', actual = %s, charged_at = now() where id = %s",
        (1_000_000, 1),
    ) in conn.updates
    assert (
        "update users set hold = greatest(0, hold - %s) where id = %s",
        (10_000_000, "user"),
    ) in conn.updates

    capped = Conn(maximum=500_000)
    settle(capped, 9)
    assert (
        "update charges set status = 'charged', actual = %s, charged_at = now() where id = %s",
        (500_000, 1),
    ) in capped.updates

    marked = Conn(maximum=2_000_000, markup=25)
    settle(marked, 10)
    assert (
        "update charges set status = 'charged', actual = %s, charged_at = now() where id = %s",
        (1_250_000, 1),
    ) in marked.updates

    conn = Conn()
    cancel(conn, 8)
    assert any("status = 'cancelled'" in sql for sql, _ in conn.updates)
    print("ok")
