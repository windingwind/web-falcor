"""Verify driver-gate outputs and generate the stack/5 harness pin in the evidence directory."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def sha256(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, content):
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gate(root, driver_class, engine_commit):
    directory = root / driver_class
    first = read(directory / "warm.json")
    cold = read(directory / "cold.json")
    details = read(directory / "driver.json")
    version = details["driver_version"]
    require(details["engine_commit"] == engine_commit, f"{driver_class} used a different engine")
    gpu = details["gpu"]
    require((driver_class == "615" and "RTX A6000" in gpu) or (driver_class == "620" and "H200" in gpu), gpu)
    require(version.startswith(driver_class + "."), f"Wrong driver for gate {driver_class}: {version}")
    for field in ("fixtureSha256", "commandSha256", "frames"):
        require(first[field] == cold[field], f"{driver_class} cold run changed {field}")
    require(first["catalog"] == cold["catalog"], f"{driver_class} cold runtime changed pass catalog")
    require(details["warm_process"] != details["cold_process"], f"{driver_class} cold process was reused")
    require(details["warm_cache"] != details["cold_cache"], f"{driver_class} cold cache was reused")
    records = {
        label: {"sha256": sha256(directory / f"{label}.json"), "path": f"{driver_class}/{label}.json"}
        for label in ("warm", "cold")
    }
    return first, {**details, "runtime": first["adapter"], "result": "passed"}, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("commit")
    parser.add_argument("tree")
    args = parser.parse_args()
    require(re.fullmatch(r"[a-f0-9]{40}", args.commit), "Expected a full 40-digit Git object ID")
    require(re.fullmatch(r"[a-f0-9]{40}", args.tree), "Expected a full 40-digit Git object ID")
    directory = args.directory
    first, cases, receipts = {}, {}, {}
    for driver_class in ("615", "620"):
        first[driver_class], cases[driver_class], receipts[driver_class] = gate(directory, driver_class, args.commit)
    prior, next_run = (first[k] for k in ("615", "620"))
    for field in ("fixtureSha256", "commandSha256", "catalog", "frames"):
        require(prior[field] == next_run[field], f"Drivers disagree on {field}")
    channel_shapes = {
        name: {key: value for key, value in data.items() if key != "sha256"}
        for name, data in prior["frames"]["sequential"].items()
    }
    write(directory / "drivers.json", cases)
    write(directory / "passes-and-channels.json", {"runtime": prior["catalog"], "replayed": channel_shapes})
    write(directory / "replay-receipts.json", {
        "fixture_sha256": prior["fixtureSha256"],
        "command_sha256": prior["commandSha256"],
        "runs": receipts,
    })
    names = ("drivers.json", "passes-and-channels.json", "replay-receipts.json")
    write(directory / "stack5-pin.json", {
        "schema": "v2r.harness-pin/stack5",
        "stack_id": "v2r-stack/5",
        "engine_commit": args.commit,
        "engine_tree": args.tree,
        "components": {name: sha256(directory / name) for name in names},
    })
    pin = sha256(directory / "stack5-pin.json")
    (directory / "stack5-pin.sha256").write_text(f"{pin}  stack5-pin.json\n")
    print(pin)


if __name__ == "__main__":
    main()
