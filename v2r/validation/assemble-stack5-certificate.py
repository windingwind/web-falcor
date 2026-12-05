"""Assemble the stack/5 driver, channel and replay manifests from raw-readback receipts."""

import argparse
import hashlib
import json
import re
from pathlib import Path


LIGHTING_PROTOCOL_COMMIT = "a208127519c97ee8b79cc569ea91f09bd6c456f6"
GATES = {"615": ("615.71.10", "RTX A6000"), "620": ("620.70.06", "H200")}
MATCHES = {
    "exactRepeat": "sequential",
    "movingRepeat": "moving",
    "cutAfterSkip": "sequential",
    "skipAfterRewind": "sequential",
}
CAPTURES = set(MATCHES) | set(MATCHES.values()) | {"skipOtherCamera"}
CHANNELS = {
    "SensorAOV.viewDepth": {"unit": "scene distance", "background": -1, "description": "Distance along camera forward."},
    "SensorAOV.rayDistance": {"unit": "scene distance", "background": -1, "description": "Euclidean distance from the camera."},
    "SensorAOV.instanceId": {"unit": "index + 1", "background": 0, "description": "Scene instance index."},
    "SensorAOV.materialId": {"unit": "index + 1", "background": 0, "description": "Scene material index."},
    "GBufferRaster.mvec": {
        "unit": "normalized UV", "cut_value": [0, 0],
        "description": "Previous UV minus current UV; origin top-left; +X right, +Y down.",
    },
    "DisplayTransform.dst": {"unit": "display RGB, sRGB-encoded"},
    "PlaceableVolume.dst": {"unit": "linear scene radiance"},
    "DeferredLighting.color": {"unit": "linear scene radiance"},
    "DeferredLighting.diffuse": {"unit": "linear scene radiance"},
    "ContactAO.ao": {"unit": "visibility factor; 1 means unoccluded"},
}
DEPTH_FORMATS = {"viewDepth": "r32float", "rayDistance": "r32float", "instanceId": "r32uint", "materialId": "r32uint"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_replay(record, mode):
    require(record["setup"]["mode"] == mode, f"Expected {mode} replay")
    frames = record["frames"]
    require(set(frames) == CAPTURES, "Replay captures missing or unrecognized")
    require(set(record["setup"]["graph"]["outputs"]) <= frames["sequential"].keys(), "Render output missing")
    if mode == "joint":
        require("Volume.dst" in frames["sequential"] and "Smoke.cells" in frames["sequential"], "Joint physics output missing")
    for actual, reference in MATCHES.items():
        require(frames[actual] == frames[reference], f"Frame {actual} differs from {reference}")
    require(frames["skipOtherCamera"]["Display.dst"] != frames["sequential"]["Display.dst"], "Cut replay did not change pose")
    commands = record["commands"]
    captures = {command["label"]: command["args"] for command in commands if "label" in command}
    events = {event["command"]: event for event in record["events"]}
    previous_epoch = None
    previous_frame = None
    jumps = set()
    for index, command in enumerate(commands):
        if command["op"] == "beginSeq":
            previous_frame = None
        if command["op"] != "stepSeq":
            continue
        args = command["args"]
        current_frame = args["frameIndex"]
        if previous_frame is not None:
            if current_frame > previous_frame + 1:
                jumps.add("skip")
            if current_frame < previous_frame:
                jumps.add("rewind")
        if previous_frame is None and current_frame > 0:
            jumps.add("skip")
        previous_frame = current_frame
        epoch = events[index]["epoch"]
        require(isinstance(epoch, int), "Missing observed history epoch")
        if previous_epoch is not None:
            require(epoch == previous_epoch + int(args["cut"]), "History epoch changed unexpectedly")
        previous_epoch = epoch
    require(jumps == {"skip", "rewind"}, "Replay needs forward skip and rewind")
    for label, channels in frames.items():
        require(set(channels) == set(frames["sequential"]), f"{label}: different output ports")
        require(all(meta["byteCount"] > 0 and re.fullmatch(r"[a-f0-9]{64}", meta["sha256"]) for meta in channels.values()),
                f"{label}: invalid readback hash or size")
        motion = channels["G.mvec"]
        zero = hashlib.sha256(bytes(motion["byteCount"])).hexdigest()
        require((motion["sha256"] == zero) == captures[label]["cut"], f"{label}: motion history disagrees with cut")
    require(captures["moving"]["cut"] is False and captures["sequential"]["cut"] is True, "Missing motion and cut pair")


def gate(root, driver_class, engine_commit, engine_tree, mode):
    directory = root / driver_class
    records = {label: read(directory / f"{label}.json") for label in ("warm", "cold")}
    details = read(directory / "driver.json")
    version, model = GATES[driver_class]
    require(details["engine_commit"] == engine_commit and details["engine_tree"] == engine_tree,
            f"{driver_class} used a different engine")
    require(details["driver_version"] == version and model in details["gpu"], f"{driver_class} unexpected GPU or driver")
    require(details["warm_process"] != details["cold_process"], f"{driver_class} cold process was reused")
    require(details["warm_cache"] != details["cold_cache"], f"{driver_class} cold cache was reused")
    hashes = {}
    for label, record in records.items():
        validate_replay(record, mode)
        require(record["fixtureSha256"] == details["inputs"]["fixture.glb"], f"{driver_class} fixture changed")
        require(record["adapter"]["adapterInfo"]["vendor"] == "nvidia", f"{driver_class} unexpected WebGPU adapter")
        hashes[label] = {"path": f"{driver_class}/{label}.json", "sha256": sha256(directory / f"{label}.json")}
    warm, cold = records["warm"], records["cold"]
    for field in ("fixtureSha256", "commandSha256", "catalog", "setup", "commands", "events", "frames"):
        require(warm[field] == cold[field], f"{driver_class} cold run changed {field}")
    hashes["driver"] = {"path": f"{driver_class}/driver.json", "sha256": sha256(directory / "driver.json")}
    return warm, {**details, "runtime": warm["adapter"], "result": "passed"}, hashes


def channel_manifest(receipt):
    setup = receipt["setup"]
    graph = setup["graph"]
    physics_graph = setup["shape"].get("physics", {}).get("graph", {})
    pass_types = {p["id"]: p["type"] for p in graph["passes"] + physics_graph.get("passes", [])}
    catalog = {p["type"]: p for p in receipt["catalog"]}
    channels = {}
    for name, data in receipt["frames"]["sequential"].items():
        instance, port = name.rsplit(".", 1)
        pass_type = pass_types[instance]
        field = next((item for item in catalog[pass_type].get("fields", []) if item["name"] == port and "out" in item["io"]), None)
        require(field is not None, f"Missing output {pass_type}.{port} in the runtime catalog")
        if pass_type == "SensorAOV":
            require(data["format"] == DEPTH_FORMATS[port], f"{name}: incorrect raw depth or ID format")
        if name == "G.mvec":
            require(data["format"] == "rg32float", f"{name}: incorrect historical motion format")
        channels[name] = {
            "instance": instance, "pass": pass_type, "port": port, "resource": field["type"],
            "description": field["desc"],
            **{key: value for key, value in data.items() if key != "sha256"},
            **CHANNELS.get(f"{pass_type}.{port}", {}),
        }
    return {"schema": "v2r.stack5-channels/1", "runtime": receipt["catalog"], "replayed": channels}


def assemble(directory, commit, tree, dry_run):
    mode = "renderer" if dry_run else "joint"
    runs, drivers, receipts = {}, {}, {}
    for driver_class in GATES:
        runs[driver_class], drivers[driver_class], receipts[driver_class] = gate(directory, driver_class, commit, tree, mode)
    first, second = runs.values()
    require(drivers["615"]["inputs"] == drivers["620"]["inputs"], "Staged input bundles differ")
    require(drivers["615"]["browser"] == drivers["620"]["browser"], "Chromium versions differ")
    for key in ("fixtureSha256", "commandSha256", "catalog", "setup", "commands", "events"):
        require(first[key] == second[key], f"Driver gates disagree on {key}")
    differences = [
        {"frame": label, "port": port, "615": first["frames"][label][port], "620": second["frames"][label][port]}
        for label, channels in first["frames"].items()
        for port, data in channels.items() if data != second["frames"][label][port]
    ]
    equal = not differences
    write(directory / "drivers.json", {"schema": "v2r.stack5-drivers/1", "mode": mode, "gates": drivers})
    write(directory / "passes-and-channels.json", channel_manifest(first))
    write(directory / "replay-receipts.json", {
        "schema": "v2r.stack5-replay/1", "mode": mode,
        "fixture_sha256": first["fixtureSha256"], "command_sha256": first["commandSha256"],
        "runs": receipts, "cross_driver": {"equal": equal, "differences": differences},
    })
    checked = sum(map(len, first["frames"].values()))
    print(f"{mode}: {checked - len(differences)}/{checked} channel hashes match across drivers")
    if dry_run:
        return
    require(equal, "Cross-driver gate failed. See replay-receipts.json.")
    write(directory / "TARGET_DRIVERS.stack5.json", {
        "schema": "v2r-target-drivers/1",
        "entries": [
            {"stack": "v2r-stack/5", "driver": version, "class": "615/620", "status": "target", "gpus": [gpu],
             "evidence": f"drivers.json#{driver_class}; replay-receipts.json"}
            for driver_class, (version, gpu) in GATES.items()
        ],
    })
    names = ("drivers.json", "passes-and-channels.json", "replay-receipts.json", "TARGET_DRIVERS.stack5.json")
    write(directory / "stack5-pin.json", {
        "schema": "v2r.harness-pin/stack5", "stack_id": "v2r-stack/5",
        "engine_commit": commit, "engine_tree": tree, "lighting_protocol_commit": LIGHTING_PROTOCOL_COMMIT,
        "components": {name: sha256(directory / name) for name in names},
    })
    digest = sha256(directory / "stack5-pin.json")
    (directory / "stack5-pin.sha256").write_text(f"{digest}  stack5-pin.json\n")
    print(digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("commit")
    parser.add_argument("tree")
    parser.add_argument("--dry-run", action="store_true", help="assemble renderer evidence without a pin or target entries")
    args = parser.parse_args()
    for object_id in (args.commit, args.tree):
        require(re.fullmatch(r"[a-f0-9]{40}", object_id), "Expected a full 40-digit Git object ID")
    for name in ("stack5-pin.json", "stack5-pin.sha256", "TARGET_DRIVERS.stack5.json"):
        require(not (args.directory / name).exists(), f"Use a new evidence directory; {name} already exists")
    assemble(args.directory, args.commit, args.tree, args.dry_run)


if __name__ == "__main__":
    main()
