"""End-to-end tests with the REAL driver and a REAL PostgreSQL server (skipped unless configured).

    set AITAWAN_PG_TEST=host=127.0.0.1;port=5432;database=postgres;user=postgres;password=YOUR_PASSWORD
    python -m pytest -q tests

Needs psycopg in this plugin's lib folder (see README). Creates and drops a table aitawan_test_<random>.
"""

import os
import sys
import time
import uuid
from pathlib import Path

import pytest

from AiTawan.messages import connection_profiles as cp
from AiTawan.sdk import NodeMessage, connections
from AiTawan.sdk.testing import capture_emits, load_plugin, run_node

SETTINGS = os.environ.get("AITAWAN_PG_TEST", "")
pytestmark = pytest.mark.skipif(not SETTINGS, reason="set AITAWAN_PG_TEST to run against a real PostgreSQL")

PLUGIN = Path(__file__).resolve().parents[1]


@pytest.fixture
def real(tmp_path, monkeypatch):
    if not SETTINGS:
        pytest.skip("AITAWAN_PG_TEST not set")
    nodes = load_plugin(PLUGIN)
    driver = sys.modules["aitawan_plugins.postgres_db.driver"]
    driver.use_driver(None)
    try:
        pg = driver.driver()
    except driver.DriverMissing as exc:
        pytest.fail(str(exc))
    kv = dict(part.split("=", 1) for part in SETTINGS.split(";") if "=" in part)
    profile = cp.ConnectionProfile(name="real_pg", host=kv.get("host", "127.0.0.1"), port=int(kv.get("port", 5432)),
                                   database=kv.get("database", "postgres"), user=kv.get("user", "postgres"),
                                   password=kv.get("password", ""), options={"connect_timeout": 5})
    monkeypatch.setenv(cp.ENV_OVERRIDE, str(tmp_path / "connections.json"))
    cp.save_profiles({"real_pg": profile})
    table = "aitawan_test_" + uuid.uuid4().hex[:8]
    conn = driver.connect(profile)
    conn.execute(f"CREATE TABLE {table} (id serial PRIMARY KEY, line text NOT NULL, result text DEFAULT 'n/a', "
                 "score float8, detail jsonb, created timestamptz, tags text[])")
    conn.commit()
    yield nodes, table, conn, pg
    conn.rollback()
    conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.commit()
    conn.close()


def _box(nodes, node_type, table, **params):
    node = nodes[node_type](f"real_{node_type}")
    node.update_params({"connection": "real_pg", "table": table, **params})
    return node


def test_connection_test_button(real):
    message = connections.get_tester("postgres")(cp.get_profile("real_pg"))
    assert message.startswith("Connected: PostgreSQL")


def test_insert_types_update_delete_query(real):
    nodes, table, conn, _ = real
    ins = _box(nodes, "PostgresInsertNode", table, mode="wait", returning="id")
    ok, err = run_node(ins, NodeMessage(payload={"line": "L1", "score": 0.5, "detail": {"boxes": [1, 2]},
                                                 "created": "2026-10-04T10:00:00+07:00", "junk": 1,
                                                 "tags": ["alice", "bob"]}))
    assert err is None, err and err.payload
    new_id = ok.payload["postgres"]["returning"][0]
    row = conn.execute(f"SELECT line, result, detail, created, tags FROM {table} WHERE id = %s",
                       [new_id]).fetchone()
    conn.rollback()
    assert row[0] == "L1" and row[1] == "n/a" and row[2] == {"boxes": [1, 2]}
    assert row[4] == ["alice", "bob"]                  # Python list -> text[] column
    assert row[3].timestamp() == 1791082800.0          # ISO text with +07:00 stored as that instant

    upd = _box(nodes, "PostgresUpdateNode", table, key_columns="id")
    ok, err = run_node(upd, NodeMessage(payload={"id": new_id, "result": "NG"}))
    assert ok.payload["postgres"]["rows"] == 1

    qry = _box(nodes, "PostgresQueryNode", table, sql=f"SELECT id, result, score FROM {table} WHERE id = %(id)s")
    ok, err = run_node(qry, NodeMessage(payload={"id": new_id}))
    assert ok.payload["postgres"]["rows"] == [{"id": new_id, "result": "NG", "score": 0.5}]

    dele = _box(nodes, "PostgresDeleteNode", table, key_columns="id")
    ok, err = run_node(dele, NodeMessage(payload={"id": new_id}))
    assert ok.payload["postgres"]["rows"] == 1
    bad, err = run_node(ins, NodeMessage(payload={"result": "no line"}))      # NOT NULL violated
    assert bad is None and "line" in err.payload["postgres"]["error"]
    for box in (ins, upd, qry, dele):
        box.dispose()


def test_queue_mode_and_stop_flush(real):
    nodes, table, conn, _ = real
    ins = _box(nodes, "PostgresInsertNode", table, batch_size=50, flush_seconds=3600)
    sent = capture_emits(ins)
    for i in range(120):
        run_node(ins, NodeMessage(payload={"line": f"Q{i}", "score": i}))
    writer = ins._writer
    end = time.monotonic() + 10
    while len(sent) < 2 and time.monotonic() < end:
        time.sleep(0.05)
    ins.on_flow_halted()                     # the last 20 rows are written on Stop
    writer.join(15)
    count = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    conn.rollback()
    assert count == 120
    ins.dispose()
