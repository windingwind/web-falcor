"""Compare measured trajectories and write figures. Requires matplotlib and Pillow."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "settings.json").read_text())
FPS = CONFIG["fps"]
COLORS = {"Blender": "#158575", "Web-Falcor": "#bd542b", "Analytic": "#636775"}


def read(path):
    return json.loads(path.read_text())


def orientation_distance(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.hypot(*a) * math.hypot(*b)
    return 2 * math.acos(min(1, abs(dot) / norm))


def rest_time(series, body):
    latest = 0
    for step, (a, b) in enumerate(zip(series, series[1:]), 1):
        left, right = a[body], b[body]
        speed = FPS * math.dist(left["position"], right["position"])
        omega = FPS * orientation_distance(left["orientation"], right["orientation"])
        if speed > 0.02 or omega > 0.12:
            latest = step
    return latest / FPS if len(series) - latest > 15 else None


def series_plot(ax, name, values, *, seconds=None, linestyle="-"):
    time = list(range(len(values))) if seconds is None else seconds
    if seconds is None:
        time = [step / FPS for step in time]
    ax.plot(time, [math.nan if value is None else value for value in values],
            label=name, color=COLORS[name], lw=1.7, ls=linestyle)


def style(ax, title, unit):
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("s", fontsize=8)
    ax.set_ylabel(unit, fontsize=8)
    ax.grid(alpha=0.22)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_channels(case, data, channels):
    figure, axes = plt.subplots(1, len(channels), figsize=(3.05 * len(channels), 2.25), layout="constrained")
    for ax, (key, title, unit) in zip(axes, channels):
        for name, values in data.items():
            if key in values:
                series_plot(ax, name, values[key], seconds=values.get("time"))
        if case == "smoke":
            ax.axvline(CONFIG[case]["windStep"] / FPS, color="#888", lw=0.8, ls="--")
        style(ax, title, unit)
    return figure


def analyze_rigid(data):
    case = CONFIG["rigid"]
    figure, axes = plt.subplots(4, 4, figsize=(11.2, 6.4), layout="constrained")
    summaries = {name: [] for name in data}
    for i, axes_row in enumerate(axes):
        for name, series in data.items():
            for axis in range(3):
                series_plot(axes_row[axis], name, [step[i]["position"][axis] for step in series])
            quaternions = [step[i]["orientation"] for step in series]
            angles = [math.degrees(orientation_distance(quaternions[0], q)) for q in quaternions]
            series_plot(axes_row[3], name, angles)
            summaries[name].append({
                "snapshotPositionM": series[case["snapshot"]][i]["position"],
                "snapshotAngleDegrees": angles[case["snapshot"]],
                "restSeconds": rest_time(series, i),
            })
        if i == 3:
            window = 18
            g = -CONFIG["gravity"][1]
            y0 = case["bodies"][i]["center"][1]
            substeps = case["substeps"]
            analytic = [y0 - g * (step / FPS) ** 2 / 2 for step in range(window + 1)]
            discrete = [y0 - g * (step * substeps) * (step * substeps + 1) / (2 * (FPS * substeps) ** 2)
                        for step in range(window + 1)]
            series_plot(axes_row[1], "Analytic", analytic, linestyle="--")
            for name, series in data.items():
                errors = [abs(series[step][i]["position"][1] - discrete[step]) for step in range(window + 1)]
                summaries[name][i]["earlyMaxFreeFallErrorM"] = max(errors)
                summaries[name][i]["earlyMaxFreeFallContinuousErrorM"] = max(
                    abs(series[step][i]["position"][1] - analytic[step]) for step in range(window + 1))
        for ax, label, unit in zip(axes_row, ("x", "height y", "z", "rotation"), ("m", "m", "m", "deg")):
            style(ax, f"Box {i + 1} · {label}", unit)
    return figure, summaries


def analyze_cloth(data):
    plot_data = {}
    summary = {}
    for name, steps in data.items():
        initial_y = steps[0]["corner"][1]
        drop = [initial_y - frame["corner"][1] for frame in steps]
        stretch = [frame["maxStretch"] * 100 for frame in steps]
        plot_data[name] = {"drop": drop, "stretch": stretch}
        moment = CONFIG["cloth"]["snapshot"]
        summary[name] = {"cornerDropAtSnapshotM": drop[moment], "peakEdgeStretchPct": max(stretch),
                         "pinMaxDriftM": max(math.dist(frame["pin"], steps[0]["pin"]) for frame in steps)}
    return plot_channels("cloth", plot_data, [("drop", "Released corner drop", "m"), ("stretch", "Largest edge stretch", "%")]), summary


def analyze_water(data):
    plot_data = {}
    summary = {}
    case = CONFIG["water"]
    base = case["initialHigh"][0]
    height = case["initialHigh"][1] - case["initialLow"][1]
    volume_liters = 1000 * math.prod(b - a for a, b in zip(case["initialLow"], case["initialHigh"]))
    speed = math.sqrt(-CONFIG["gravity"][1] * height)
    until = (base - case["initialLow"][0]) / speed
    time = [step / FPS for step in range(round(until * FPS) + 1)]
    plot_data["Analytic"] = {"wetFront": [base + 2 * speed * t for t in time], "time": time}
    for name, steps in data.items():
        plot_data[name] = {key: [step[key] for step in steps] for key in ("wetFront", "meshHeight")}
        volumes = [step["meshVolume"] for step in steps]
        plot_data[name]["volume"] = [1000 * v for v in volumes]
        useful = [step["wetFront"] - base for step in steps[:len(time)] if step["wetFront"] is not None]
        assert useful
        shot = steps[case["snapshot"]]
        summary[name] = {
            "wetFrontAtSnapshotM": shot["wetFront"],
            "heightAtSnapshotM": shot["meshHeight"],
            "meshFirstLiters": 1000 * volumes[0], "meshLastLiters": 1000 * volumes[-1],
            "meshChangePct": 100 * (volumes[-1] / volumes[0] - 1),
            "meshVolumeAtSnapshotL": 1000 * shot["meshVolume"],
        }
        for key in ("particleVolume", "gridVolume"):
            if key in shot:
                summary[name][key + "FirstLiters"] = 1000 * steps[0][key]
                summary[name][key + "LastLiters"] = 1000 * steps[-1][key]
        if "maxSpeed" in shot:
            summary[name]["firstStepMaxSpeedMps"] = steps[1]["maxSpeed"]
    summary["Analytic"] = {"idealWetFrontMps": 2 * speed, "validUntilReflectedWaveSeconds": until, "initialLiters": volume_liters}
    return plot_channels("water", plot_data, [("wetFront", "Wet front", "m"), ("meshHeight", "Surface height, P95", "m"), ("volume", "Volume enclosed by mesh", "L")]), summary


def analyze_smoke(data):
    plot_data = {}
    summary = {}
    case = CONFIG["smoke"]
    for name, steps in data.items():
        plot_data[name] = {key: [step[key] for step in steps] for key in ("centerHeight", "upperCenterX")}
        end = case["snapshot"]
        start = case["windStep"] - 1
        upper = [step["upperCenterX"] for step in steps[start:end + 1]]
        summary[name] = {
            "upperDriftAtSnapshotM": upper[-1] - upper[0] if upper[-1] is not None and upper[0] is not None else None,
            "upperCenterAtSnapshotM": upper[-1],
            "meanRiseMps": FPS * (steps[end]["centerHeight"] - steps[start]["centerHeight"]) / (end - start),
        }
    return plot_channels("smoke", plot_data, [("centerHeight", "Plume center height", "m"), ("upperCenterX", "Upper plume center x", "m")]), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blender", type=Path, help="Directory with per-case Blender metrics and frames")
    parser.add_argument("renderer", type=Path, help="Directory with per-case Web-Falcor metrics and frames")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyzers = {"rigid": analyze_rigid, "cloth": analyze_cloth, "water": analyze_water, "smoke": analyze_smoke}
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for case, analyze in analyzers.items():
        inputs = {"Blender": args.blender / case, "Web-Falcor": args.renderer / case}
        data = {engine: read(path / "metrics.json")["steps"] for engine, path in inputs.items()}
        assert all(len(steps) == 1 + CONFIG[case]["steps"] for steps in data.values())
        figure, summary[case] = analyze(data)
        figure.savefig(args.output / f"{case}-curves.svg", transparent=True)
        plt.close(figure)
        for engine, suffix, extension in (("Blender", "blender", "png"), ("Web-Falcor", "renderer", "ppm")):
            with Image.open(inputs[engine] / f"frame.{extension}") as frame:
                frame.save(args.output / f"{case}-{suffix}.png")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
