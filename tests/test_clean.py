import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from clean import load, clean, build

HEAD = "vru+line call_id customer_id priority type date vru_entry vru_exit vru_time q_start q_exit q_time outcome ser_start ser_exit ser_time server"


def row(i, qs, qe, outcome, ss="0:00:00", se="0:00:00", server="NO_SERVER"):
    return f"AA0101 {i} 0 0 PS 990101 9:00:00 9:00:05 5 {qs} {qe} 0 {outcome} {ss} {se} 0 {server}"


def test_features(tmp_path):
    rows = [row(1, "9:00:10", "9:01:10", "AGENT", "9:01:10", "9:05:00", "A"),
            row(2, "9:00:30", "9:00:50", "HANG"),
            row(3, "9:02:00", "9:05:00", "AGENT", "9:05:00", "9:06:00", "A"),
            row(4, "9:03:00", "9:03:10", "PHANTOM")]
    (tmp_path / "january.txt").write_text("\n".join([HEAD, *rows]))
    out = build(clean(load(tmp_path))).reset_index(drop=True)
    assert list(out["wait"]) == [60, 20, 180]
    assert list(out["queue_len"]) == [0, 1, 0]
    assert out.loc[2, "busy_agents"] == 1
    assert out.loc[2, "last_wait"] == 60
