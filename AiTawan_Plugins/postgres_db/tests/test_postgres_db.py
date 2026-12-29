"""Tests of the PostgreSQL plugin without a database server (fake driver).

Run in this folder with the platform's Python:   python -m pytest -q tests
The real driver + server are tested by test_postgres_real.py (skipped unless configured).
"""

import datetime
import decimal
import sys
import time
from pathlib import Path

import pytest

from AiTawan.messages import connection_profiles as cp
from AiTawan.sdk import NodeMessage, NodeUserError, connections
from AiTawan.sdk.testing import capture_emits, load_plugin, run_node

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_psycopg as fake  # noqa: E402

NODES = load_plugin(PLUGIN)
PKG = "aitawan_plugins.postgres_db"
driver = sys.modules[f"{PKG}.driver"]
sqlgen = sys.modules[f"{PKG}.sqlgen"]
writer_mod = sys.modules[f"{PKG}.writer"]
pool_mod = sys.modules[f"{PKG}.pool"]
buffer_mod = sys.modules[f"{PKG}.buffer"]


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv(cp.ENV_OVERRIDE, str(tmp_path / "connections.json"))
    cp.save_profiles({"test_pg": cp.ConnectionProfile(name="test_pg", host="db.local", port=5432,
                                                      database="factory", user="qc", password="pw",
                                                      options={"connect_timeout": 3, "statement_timeout_ms": 5000})})
    state = fake.reset()
    driver.use_driver(fake)
    monkeypatch.setattr(writer_mod, "RETRY_SECONDS", 0.05)
    yield state
    import threading
    for t in threading.enumerate():                     # let background writers finish their final flush
        if t.name.startswith("postgres-insert-"):
            t.join(15)
    driver.use_driver(None)
    assert pool_mod.open_pools() == {}, "a box did not give its pool back"


def make(node_type, **params):
    node = NODES[node_type](f"t_{node_type}")
    node.update_params({"connection": "test_pg", "table": "inspection", **params})
    return node


def msg(**payload):
    return NodeMessage(payload={"timestamp": "2026-10-04T10:00:00", **payload})


def wait_until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


# ------------------------------------------------------------------------------------------ loading
def test_plugin_loads_four_boxes_with_two_outputs():
    assert set(NODES) == {"PostgresInsertNode", "PostgresUpdateNode", "PostgresDeleteNode", "PostgresQueryNode"}
    for cls in NODES.values():
        spec = cls.define_spec()
        assert spec.outputs == 2 and spec.category == "Database"
        conn = spec.get_param("connection")
        assert conn.type == "select" and conn.options_from == "connections:postgres"


def test_release_rules():
    from AiTawan.core.plugin_loader import release_problems
    assert release_problems(PLUGIN) == []


# ------------------------------------------------------------------------------------------ SQL text
def test_identifiers_are_quoted_and_values_are_parameters():
    q = sqlgen.quote_ident
    assert q('a"b') == '"a""b"' and q("x%y") == '"x%%y"'
    stmts = sqlgen.build_insert(None, "inspection", [{"line": "L1", "result": "OK"}, {"line": "L2"}],
                                ["id", "line", "result"])
    assert stmts == [('INSERT INTO "inspection" ("line", "result") VALUES (%s, %s), (%s, DEFAULT)',
                      ["L1", "OK", "L2"])]


def test_upsert_and_returning():
    sql, _ = sqlgen.build_insert("qc", "t", [{"sn": "A", "v": 1}], ["sn", "v"], "update", ["sn"], ["id"])[0]
    assert sql == ('INSERT INTO "qc"."t" ("sn", "v") VALUES (%s, %s) ON CONFLICT ("sn") DO UPDATE SET '
                   '"v" = EXCLUDED."v" RETURNING "id"')
    sql, _ = sqlgen.build_insert(None, "t", [{"sn": "A"}], ["sn"], "do_nothing")[0]
    assert sql.endswith("ON CONFLICT DO NOTHING")
    with pytest.raises(sqlgen.SqlError, match="Conflict columns"):
        sqlgen.build_insert(None, "t", [{"sn": "A"}], ["sn"], "update", [])


def test_large_batch_is_split_under_the_parameter_limit():
    rows = [{"a": i, "b": i} for i in range(20000)]
    stmts = sqlgen.build_insert(None, "t", rows, ["a", "b"])
    assert len(stmts) == 2 and all(len(p) <= sqlgen.MAX_PARAMS_PER_STATEMENT for _, p in stmts)
    assert sum(len(p) for _, p in stmts) == 40000


def test_update_delete_need_every_key():
    sql, params = sqlgen.build_update(None, "t", {"id": 5, "result": "NG", "line": "L1"}, ["id"], ["result"])
    assert sql == 'UPDATE "t" SET "result" = %s WHERE "id" = %s' and params == ["NG", 5]
    with pytest.raises(sqlgen.SqlError, match="key value missing"):
        sqlgen.build_delete(None, "t", {"line": "L1"}, ["id"])
    with pytest.raises(sqlgen.SqlError, match="Key columns"):
        sqlgen.build_delete(None, "t", {"id": 1}, [])


def test_table_names_and_data_key():
    assert sqlgen.split_table("qc.inspection") == ("qc", "inspection")
    assert sqlgen.split_table(" inspection ") == (None, "inspection")
    with pytest.raises(sqlgen.SqlError):
        sqlgen.split_table("")
    payload = {"detect": {"summary": {"count": 3}}, "timestamp": "x"}
    assert sqlgen.pick_data(payload, "detect.summary") == {"count": 3}
    with pytest.raises(sqlgen.SqlError, match="has no 'nope'"):
        sqlgen.pick_data(payload, "nope")
    # one value: written to the column named like the key (owner's case: Data from = result, a text)
    assert sqlgen.pick_data({"result": "OK", "timestamp": "x"}, "result") == {"result": "OK"}
    assert sqlgen.pick_data(payload, "detect.summary.count") == {"count": 3}


def test_prepare_row_keeps_only_columns_and_wraps_json():
    cols = {"id": "int4", "line": "text", "detail": "jsonb"}
    row = sqlgen.prepare_row({"line": "L1", "detail": {"boxes": [1, 2]}, "timestamp": "t"}, cols, "ignore", fake.Jsonb)
    assert row == {"line": "L1", "detail": fake.Jsonb({"boxes": [1, 2]})}
    with pytest.raises(sqlgen.SqlError, match="not columns"):
        sqlgen.prepare_row({"line": "L1", "zzz": 1}, cols, "error", fake.Jsonb)
    with pytest.raises(sqlgen.SqlError, match="cannot store a dict"):
        sqlgen.prepare_row({"line": {"a": 1}}, cols, "ignore", fake.Jsonb)
    with pytest.raises(sqlgen.SqlError, match="none of the data keys"):
        sqlgen.prepare_row({"x": 1}, cols, "ignore", fake.Jsonb)


def test_query_params_and_json_safe_values():
    assert sqlgen.query_params("SELECT 1", {}) is None
    assert sqlgen.query_params("SELECT * FROM t WHERE a = %(a)s AND b LIKE 'x%%'", {"a": 1, "z": 2}) == {"a": 1}
    with pytest.raises(sqlgen.SqlError, match="no 'line'"):
        sqlgen.query_params("SELECT %(line)s", {})
    assert sqlgen.json_safe({"d": decimal.Decimal("1.5"), "t": datetime.datetime(2026, 1, 2, 3, 4, 5),
                             "b": b"\x00\x01"}) == {"d": 1.5, "t": "2026-01-02T03:04:05", "b": "AAE="}


# ------------------------------------------------------------------------------------------ duplicate / queue
def test_dedupe_ignores_timestamp_and_allows_one_per_window():
    d = buffer_mod.Deduper()
    assert d.accept({"a": 1, "timestamp": "t1"}, 10, [], now=100.0)
    assert not d.accept({"a": 1, "timestamp": "t2"}, 10, [], now=105.0)
    assert d.accept({"a": 1, "timestamp": "t3"}, 10, [], now=110.0)
    assert d.accept({"a": 2}, 10, [], now=111.0)


def test_queue_limit_policies():
    q = buffer_mod.RowQueue()
    for i in range(5):
        q.add(i, 3, "drop_oldest")
    assert q.take(10) == [2, 3, 4] and q.dropped == 2
    q2 = buffer_mod.RowQueue()
    for i in range(5):
        q2.add(i, 3, "drop_newest")
    assert q2.take(10) == [0, 1, 2]


# ------------------------------------------------------------------------------------------ Insert box
def test_insert_wait_mode_returns_id_on_output_1(db):
    node = make("PostgresInsertNode", mode="wait", returning="id")
    out = run_node(node, msg(line="L1", result="OK", score=0.98, extra="skipped"))
    ok, err = out
    assert err is None and ok.payload["postgres"]["ok"] is True
    assert ok.payload["postgres"]["returning"] == [1] and ok.payload["postgres"]["rows"] == 1
    sql, params = db.committed[-1]
    assert sql.startswith('INSERT INTO "inspection" ("line", "result", "score") VALUES')
    assert params == ["L1", "OK", 0.98]
    assert db.last_kwargs["dbname"] == "factory" and db.last_kwargs["password"] == "pw"
    assert db.last_kwargs["options"] == "-c statement_timeout=5000"
    node.dispose()


def test_insert_wait_mode_errors_go_to_output_2(db):
    node = make("PostgresInsertNode", mode="wait")
    db.fail_values.add("BAD")
    ok, err = run_node(node, msg(line="BAD"))
    assert ok is None and err.payload["postgres"]["ok"] is False and "invalid input" in err.payload["postgres"]["error"]
    assert node.status == "error"
    node.update_params({"connection": "missing_pg"})
    ok, err = run_node(node, msg(line="L1"))
    assert "does not exist on this PC" in err.payload["postgres"]["error"]
    node.update_params({"connection": ""})
    with pytest.raises(NodeUserError, match="Choose a Connection"):
        run_node(node, msg(line="L1"))
    node.dispose()


def test_insert_queue_mode_writes_batches_in_background(db):
    node = make("PostgresInsertNode", batch_size=3, flush_seconds=60)
    sent = capture_emits(node)
    for i in range(3):
        assert run_node(node, msg(line=f"L{i}")) is None          # nothing waits for the database
    assert wait_until(lambda: sent)
    summary = sent[0][0].payload["postgres"]
    assert summary["ok"] and summary["rows"] == 3 and summary["written_total"] == 3
    assert db.rows_written() == 3
    node.dispose()


def test_flush_after_seconds(db):
    node = make("PostgresInsertNode", batch_size=100, flush_seconds=0.1)
    sent = capture_emits(node)
    run_node(node, msg(line="L1"))
    assert wait_until(lambda: db.rows_written() == 1, 3.0) and wait_until(lambda: sent)
    node.dispose()


def test_stop_flow_writes_what_is_waiting(db):
    node = make("PostgresInsertNode", batch_size=1000, flush_seconds=3600)
    for i in range(25):
        run_node(node, msg(line=f"L{i}"))
    writer = node._writer
    assert db.rows_written() == 0
    node.on_flow_halted()                                          # Stop Flow: must not block
    writer.join(5)
    assert not writer.is_alive() and db.rows_written() == 25
    assert pool_mod.open_pools() == {}                             # pool closed with its last user
    node.dispose()


def test_database_down_keeps_rows_and_retries(db):
    node = make("PostgresInsertNode", batch_size=2, flush_seconds=60)
    sent = capture_emits(node)
    db.reachable = False
    run_node(node, msg(line="A"))
    run_node(node, msg(line="B"))
    assert wait_until(lambda: node.status == "error" and "not reachable" in (node.error or ""))
    assert db.rows_written() == 0 and node.waiting() == 2
    db.reachable = True
    assert wait_until(lambda: db.rows_written() == 2)
    assert wait_until(lambda: any(e[0] is not None for e in sent))
    node.dispose()


def test_bad_row_in_batch_goes_to_output_2_others_are_written(db):
    node = make("PostgresInsertNode", batch_size=3, flush_seconds=60)
    sent = capture_emits(node)
    db.fail_values.add("BAD")
    for v in ("L1", "BAD", "L3"):
        run_node(node, msg(line=v))
    assert wait_until(lambda: len(sent) >= 2)
    ok = [e[0] for e in sent if e[0] is not None]
    bad = [e[1] for e in sent if e[1] is not None]
    assert ok[0].payload["postgres"]["rows"] == 2 and db.rows_written() == 2
    assert bad[0].payload["postgres"]["row"]["line"] == "BAD"
    node.dispose()


def test_duplicates_are_skipped(db):
    node = make("PostgresInsertNode", mode="wait", dedupe=True, dedupe_seconds=60)
    assert run_node(node, msg(line="L1", result="OK"))[0] is not None
    assert run_node(node, NodeMessage(payload={"line": "L1", "result": "OK", "timestamp": "later"})) is None
    assert run_node(node, msg(line="L1", result="NG"))[0] is not None
    assert db.rows_written() == 2
    node.dispose()


def test_queue_limit_drops_and_reports(db):
    node = make("PostgresInsertNode", batch_size=1000, flush_seconds=3600, queue_limit=5)
    for i in range(8):
        run_node(node, msg(line=f"L{i}"))
    assert node.waiting() == 5 and node.status == "error" and "queue full" in node.error
    node.dispose()


# ------------------------------------------------------------------------------------------ Update / Delete / Query
def test_update_and_no_match(db):
    node = make("PostgresUpdateNode", key_columns="id")
    ok, err = run_node(node, msg(id=7, result="NG", line="L2"))
    assert ok.payload["postgres"]["rows"] == 1
    assert db.committed[-1] == ('UPDATE "inspection" SET "result" = %s, "line" = %s WHERE "id" = %s', ["NG", "L2", 7])
    db.match_count = 0
    node.update_params({"no_match": "output 2"})
    ok, err = run_node(node, msg(id=8, result="NG"))
    assert ok is None and err.payload["postgres"]["error"] == "no row with this key"
    node.update_params({"key_columns": "nope"})
    ok, err = run_node(node, msg(id=8, result="NG"))
    assert "not columns of table" in err.payload["postgres"]["error"]
    node.dispose()


def test_delete_needs_key_value(db):
    node = make("PostgresDeleteNode", key_columns="id")
    ok, err = run_node(node, msg(id=3))
    assert ok.payload["postgres"]["rows"] == 1 and db.committed[-1][0] == 'DELETE FROM "inspection" WHERE "id" = %s'
    ok, err = run_node(node, msg(line="L1"))
    assert ok is None and "key value missing" in err.payload["postgres"]["error"]
    node.dispose()


def test_query_rows_are_json_and_limited(db):
    node = make("PostgresQueryNode", sql="SELECT a FROM t WHERE line = %(line)s", max_rows=2)
    db.query_rows = [(decimal.Decimal("1.25"),), (2,), (3,)]
    ok, err = run_node(node, msg(line="L1"))
    res = ok.payload["postgres"]
    assert res["rows"] == [{"a": 1.25}, {"a": 2}] and res["truncated"] is True and res["columns"] == ["a"]
    assert db.statements[-1] == ("SELECT a FROM t WHERE line = %(line)s", {"line": "L1"})
    ok, err = run_node(node, msg(other=1))
    assert "no 'line'" in err.payload["postgres"]["error"]
    node.dispose()


# ------------------------------------------------------------------------------------------ connections
def test_connection_test_button_uses_this_plugin(db):
    tester = connections.get_tester("postgres")
    message = tester(cp.get_profile("test_pg"))
    assert message.startswith("Connected: PostgreSQL 16.4") and "'factory'" in message


def test_boxes_share_one_pool_per_connection(db):
    a, b = make("PostgresUpdateNode"), make("PostgresDeleteNode")
    run_node(a, msg(id=1, result="OK"))
    run_node(b, msg(id=1))
    assert pool_mod.open_pools() == {"test_pg": 2} and db.connects == 1
    a.on_flow_halted()
    assert pool_mod.open_pools() == {"test_pg": 1}
    b.on_flow_halted()
    assert pool_mod.open_pools() == {}
    a.dispose()
    b.dispose()


def test_driver_missing_explains_the_install_command(monkeypatch):
    driver.use_driver(None)
    monkeypatch.setattr(driver, "_module", None)
    import builtins
    real_import = builtins.__import__

    def no_psycopg(name, *args, **kwargs):
        if name == "psycopg" or name.startswith("psycopg."):
            raise ImportError("No module named 'psycopg'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(driver.importlib, "import_module", lambda name: no_psycopg(name))
    with pytest.raises(driver.DriverMissing, match=r"pip install --target .*lib.* \"psycopg\[binary\]\""):
        driver.driver()


# ------------------------------------------------------------------------------------------ column mapping
DETECT = {"detect": {"count": 2, "objects": [{"class": "scratch", "conf": 0.91}, {"class": "dent", "conf": 0.7}]},
          "line": "L1"}


def test_mapping_parse_and_paths():
    m = sqlgen.parse_mapping("result = detect.objects[0].class\n# comment\n\nscore=detect.objects.1.conf\n")
    assert [(c, t) for c, _, t in m] == [("result", "detect.objects[0].class"), ("score", "detect.objects.1.conf")]
    assert sqlgen.apply_mapping(DETECT, m) == {"result": "scratch", "score": 0.7}
    assert sqlgen.apply_mapping(DETECT, sqlgen.parse_mapping("result = detect.objects[5].class\nline = line")) == {
        "line": "L1"}                                              # missing path -> column left out
    with pytest.raises(sqlgen.SqlError, match="line 1: write  column = path"):
        sqlgen.parse_mapping("just text")
    with pytest.raises(sqlgen.SqlError, match="mapped twice"):
        sqlgen.parse_mapping("a = x\na = y")
    with pytest.raises(sqlgen.SqlError, match="none of the mapped paths"):
        sqlgen.apply_mapping(DETECT, sqlgen.parse_mapping("a = nope.x"))


def test_insert_with_mapping_writes_nested_values_under_other_names(db):
    node = make("PostgresInsertNode", mode="wait", mapping=(
        "line = line\nresult = detect.objects[0].class\nscore = detect.objects[0].conf\n"
        "detail = detect\ncreated = timestamp"))
    ok, err = run_node(node, msg(**DETECT))
    assert err is None, err and err.payload
    sql, params = db.committed[-1]
    assert sql.startswith('INSERT INTO "inspection" ("line", "result", "score", "detail", "created") VALUES')
    assert params[:3] == ["L1", "scratch", 0.91] and params[3] == fake.Jsonb(DETECT["detect"])
    assert params[4] == "2026-10-04T10:00:00"
    node.dispose()


def test_mapping_to_a_column_that_does_not_exist_is_reported(db):
    node = make("PostgresInsertNode", mode="wait", mapping="defect_cnt = detect.count")
    ok, err = run_node(node, msg(**DETECT))
    assert ok is None and "defect_cnt" in err.payload["postgres"]["error"]
    node.update_params({"mapping": "oops"})
    ok, err = run_node(node, msg(**DETECT))
    assert ok is None and "Column mapping line 1" in err.payload["postgres"]["error"]
    node.dispose()


def test_queue_mode_and_update_use_the_mapping(db):
    node = make("PostgresInsertNode", batch_size=1, flush_seconds=60, mapping="result = detect.objects[1].class")
    sent = capture_emits(node)
    run_node(node, msg(**DETECT))
    assert wait_until(lambda: sent) and db.committed[-1][1] == ["dent"]
    node.dispose()
    upd = make("PostgresUpdateNode", key_columns="id", mapping="id = job.id\nresult = detect.objects[0].class")
    ok, err = run_node(upd, msg(job={"id": 9}, **DETECT))
    assert db.committed[-1] == ('UPDATE "inspection" SET "result" = %s WHERE "id" = %s', ["scratch", 9])
    upd.dispose()


def test_data_from_a_single_value(db):
    node = make("PostgresInsertNode", mode="wait", data_key="result")
    ok, err = run_node(node, msg(result="NG", line="ignored"))
    assert err is None and db.committed[-1] == ('INSERT INTO "inspection" ("result") VALUES (%s)', ["NG"])
    node.dispose()


def test_data_that_does_not_fit_goes_to_output_2(db):
    node = make("PostgresInsertNode", mode="wait", data_key="missing_key")
    ok, err = run_node(node, msg(result="NG"))
    assert ok is None and "has no 'missing_key'" in err.payload["postgres"]["error"] and node.status == "error"
    node.dispose()


def test_lists_go_into_array_columns_and_char_is_refused():
    cols = {"names": "_text", "codes": "_int4", "initials": "_char", "flag": "char", "detail": "jsonb", "line": "text"}
    row = sqlgen.prepare_row({"names": ["alice", "bob"], "codes": (1, 2), "detail": ["x"]}, cols, "ignore", fake.Jsonb)
    assert row == {"names": ["alice", "bob"], "codes": [1, 2], "detail": fake.Jsonb(["x"])}
    assert sqlgen.prepare_row({"initials": ["a", "b"], "flag": "Y"}, cols, "ignore", fake.Jsonb) == {
        "initials": ["a", "b"], "flag": "Y"}
    with pytest.raises(sqlgen.SqlError, match="only the first letter.*text\\[\\]"):
        sqlgen.prepare_row({"initials": ["alice"]}, cols, "ignore", fake.Jsonb)
    with pytest.raises(sqlgen.SqlError, match="or an array column"):
        sqlgen.prepare_row({"line": ["a"]}, cols, "ignore", fake.Jsonb)
    with pytest.raises(sqlgen.SqlError, match="items cannot be dicts"):
        sqlgen.prepare_row({"names": [{"a": 1}]}, cols, "ignore", fake.Jsonb)
