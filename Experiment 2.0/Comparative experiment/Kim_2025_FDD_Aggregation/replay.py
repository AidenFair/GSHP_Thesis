"""Replay PNNL's four published example files through the original diagnostic classes."""
import ast
import csv
import gzip
import hashlib
import json
import logging
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace

from dateutil import tz
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent
AGENTS = ROOT / "sources/volttron-pnnl-applications-main/EnergyEfficiency"
RESULTS = ROOT / "results"
LEVELS = ("low", "normal", "high")


def module(name, **items):
    """Supply only the platform interfaces used for passive offline replay."""
    mod = ModuleType(name)
    for key, value in items.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    if "." in name:
        parent, short = name.rsplit(".", 1)
        setattr(sys.modules[parent], short, mod)
    return mod


def install_transport():
    # All application code stays in the pinned source package. No external bus or actuators.
    logging.basicConfig(level=logging.CRITICAL)
    quiet = lambda *args, **kwargs: None
    for name in ["volttron", "volttron.platform", "volttron.platform.agent",
                 "volttron.platform.messaging", "volttron.platform.vip"]:
        module(name)
    module("volttron.platform.agent.utils", setup_logging=quiet,
           format_timestamp=lambda stamp: stamp.isoformat(), load_config=lambda config: config)
    module("volttron.platform.agent.math_utils", mean=lambda values: sum(values) / len(values))
    module("volttron.platform.jsonapi", dumps=json.dumps)
    module("volttron.platform.jsonrpc", RemoteError=RuntimeError)
    module("gevent", sleep=quiet)
    module("volttron.platform.messaging.headers", CONTENT_TYPE="Content-Type", DATE="Date")
    module("volttron.platform.messaging.topics",
           DEVICES_VALUE=lambda **v: "/".join(str(x) for x in v.values() if x),
           RECORD=lambda subtopic: subtopic)

    class PassiveAgent:
        def __init__(self, **kwargs):
            self.core = SimpleNamespace(identity="local CSV replay")
            self.vip = SimpleNamespace(
                config=SimpleNamespace(set_default=quiet, subscribe=quiet),
                pubsub=SimpleNamespace(unsubscribe=quiet, subscribe=quiet))

    module("volttron.platform.vip.agent", Agent=PassiveAgent,
           Core=SimpleNamespace(receiver=lambda *args: lambda fn: fn))
    sys.path[:0] = [str(AGENTS / "EconomizerRCxAgent"), str(AGENTS / "AirsideRCxAgent")]


def config(path):
    return json.loads("\n".join(line.split("#", 1)[0] for line in path.read_text().splitlines()))


def measurement(value):
    try:
        number = float(value)
        return number if number == number else None
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=65536)
def limits(n):
    return int(binom.ppf(.025, n, .5)), n // 2, int(binom.ppf(.975, n, .5))


def aggregate(faults, passes, level):
    n = faults + passes
    if n <= 5:
        return "inconclusive"
    bound = limits(n)[{"high": 0, "normal": 1, "low": 2}[level]]
    # Literal CDF comparison from filters.js, including floating-point saturation.
    return "fault" if binom.cdf(bound, n, .5) <= binom.cdf(faults, n, .5) else "okay"


def replay(path):
    from airside.airside_agent import AirsideAgent
    from economizer.economizer_agent import EconomizerAgent

    airside = path.name == "airside_sample.csv"
    settings = config(path.parents[2] / "config")
    # Paired AHU sensor scenarios contain a chilled-water valve, not an RTU compressor call.
    if not airside and path.name != "sample_data.csv":
        settings["arguments"]["device_type"] = "ahu"
        settings["arguments"]["point_mapping"]["cool_call"] = "CHW Valve"
        speed = "Fan Speed" if "when it should not" in path.name else "SupplyFanSpeed"
        settings["arguments"]["point_mapping"]["supply_fan_speed"] = speed

    destination = RESULTS / path.stem
    destination.mkdir(parents=True, exist_ok=True)
    count = Counter()
    daily = defaultdict(Counter)
    missing_timestamp = 0
    n_rows = 0
    energy_rows = 0
    out = gzip.open(destination / "events.csv.gz", "wt", encoding="utf8", newline="")
    writer = csv.writer(out)
    writer.writerow(["timestamp", "diagnostic", "low", "normal", "high"])
    energy_file = gzip.open(destination / "energy_impact.csv.gz", "wt", encoding="utf8", newline="")
    energy = csv.writer(energy_file)
    energy.writerow(["timestamp", "diagnostic", *LEVELS])

    def collect(stamp, key, values):
        nonlocal energy_rows
        if key.endswith("/energy impact"):
            energy.writerow([str(stamp), key.split("/")[0], *(values[s] for s in LEVELS)])
            energy_rows += 1
            return
        if "diagnostic message" not in key:
            return
        name = key.split("/")[0]
        stamp = str(stamp)
        writer.writerow([stamp, name, *(values[s] for s in LEVELS)])
        for sensitivity, code in values.items():
            # In the PNNL UI numeric result codes end in .0 (pass), .1 (fault),
            # .2 (inconclusive) or .3 (off), with a special inconclusive -99.0.
            digit = str(abs(float(code))).split(".")[1][0]
            state = "inconclusive" if float(code) == -99 else {
                "0": "okay", "1": "fault", "2": "inconclusive", "3": "off"
            }[digit]
            daily[(stamp[:10], name, sensitivity)][state] += 1
        count[name] += 1

    class LocalEconomizer(EconomizerAgent):
        def publish_analysis_results(self):
            for key, (topic, payload) in self.results_publish:
                message = json.loads(payload)
                # Some upstream precondition paths serialize the Python dict twice.
                if isinstance(message, str):
                    message = ast.literal_eval(message)
                collect(key.split("&", 1)[1], topic, message)
            self.results_publish.clear()

    class LocalAirside(AirsideAgent):
        def publish_results(self, timestamp, diagnostic_topic, diagnostic_result):
            collect(timestamp, diagnostic_topic, diagnostic_result)

    agent = LocalAirside(settings) if airside else LocalEconomizer(settings)
    if airside:
        agent.configure_main("config", "NEW", settings)
    local_zone = tz.gettz("US/Pacific")
    try:
        with path.open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                n_rows += 1
                raw_time = row.pop("Timestamp")
                if not raw_time:
                    missing_timestamp += 1
                    continue
                timestamp = (datetime.fromisoformat(raw_time) if "T" in raw_time
                             else datetime.strptime(raw_time, "%m/%d/%Y %H:%M"))
                timestamp = timestamp.replace(tzinfo=local_zone)
                values = {k: measurement(v) for k, v in row.items() if k}
                if airside:
                    # Each CSV row already holds the synchronized AHU and VAV bus messages.
                    fields = {"&".join(reversed(k.split("/"))): v for k, v in values.items()
                              if v is not None}
                    agent.run_diagnostics(timestamp, fields)
                else:
                    agent.new_data_message(None, None, None, None, {"Date": timestamp.isoformat()}, [values])
    finally:
        out.close()
        energy_file.close()

    grouped = defaultdict(Counter)
    for (day, name, level), counts in daily.items():
        year, week, _ = date.fromisoformat(day).isocalendar()
        for period, start in (("daily", day), ("weekly", f"{year}-W{week:02d}"), ("monthly", day[:7])):
            grouped[period, start, name, level].update(counts)
    with (destination / "periods.csv").open("w", newline="", encoding="utf8") as stream:
        w = csv.writer(stream)
        w.writerow(["period", "interval", "diagnostic", "sensitivity", "fault", "okay",
                    "inconclusive", "off", "aggregate"])
        for key, counts in sorted(grouped.items()):
            w.writerow([*key, *(counts[k] for k in ("fault", "okay", "inconclusive", "off")),
                        aggregate(counts["fault"], counts["okay"], key[-1])])
    return {"fixture": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "input_rows": n_rows, "no_timestamp": missing_timestamp,
            "diagnostic_events": sum(count.values()), "by_diagnostic": dict(count),
            "aggregate_rows": len(grouped), "energy_impact_rows": energy_rows}


if __name__ == "__main__":
    install_transport()
    RESULTS.mkdir(exist_ok=True)
    paths = sorted(AGENTS.rglob("*.csv"))
    if len(sys.argv) > 1:
        paths = [p for p in paths if p.name in sys.argv[1:]]
    if not paths:
        raise SystemExit("No matching source fixture")
    summaries = []
    for path in paths:
        print(f"Replaying {path.name}", flush=True)
        result = replay(path)
        summaries.append(result)
        (RESULTS / path.stem / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        print(result, flush=True)
    if len(paths) == 4:
        (RESULTS / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf8")
