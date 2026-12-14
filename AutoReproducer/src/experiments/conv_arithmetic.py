"""Run the original convolution arithmetic generators up to their TeX output."""
import json
from pathlib import Path
import re
import runpy
import sys


def _read_output(tex, step, numerical):
    # Only the cyan output scope contains predictions. The earlier input
    # scope also contains node labels, including the moving kernel weights.
    _, _, output = tex.decode("ascii").partition(r"\draw[fill=cyan]")
    grid = re.match(
        r" \(0,0\) rectangle \(([1-9]\d*),\1\);\s*"
        r"\\draw\[step=10mm, base03, thick\] \(0,0\) grid \(\1,\1\);", output)
    if not grid:
        raise ValueError("Missing or inconsistent square output grid")
    size = int(grid[1])
    row, col = divmod(step, size)
    y = size - 1 - row
    focus = rf"\draw[base03, thick] ({col},{y}) rectangle ({col + 1},{y + 1});"
    if y < 0 or focus not in output:
        raise ValueError(f"Incorrect highlighted output cell at step {step}")
    if not numerical:
        return size, None

    # TikZ measures y from below. Return rows in image order, top to bottom.
    nodes = re.findall(r"\\node \(node\) at \((\d+)\.5,(\d+)\.5\) \{\\tiny (\d+\.\d)\};", output)
    values = {(size - 1 - int(y), int(x)): float(value) for x, y, value in nodes}
    if (len(nodes) != size ** 2 or len(values) != size ** 2
            or any(not (0 <= i < size and 0 <= j < size) for i, j in values)):
        raise ValueError("Numerical output cells missing, duplicated or out of bounds")
    return size, [[values[i, j] for j in range(size)] for i in range(size)]


def main():
    plan = json.loads(Path("figure_plan.json").read_text(encoding="utf-8")) if "--plan" in sys.argv else None
    generator = plan["generator"] if plan else "bin/generate_makefile"
    renderer = plan["renderer"] if plan else "bin/produce_figure"
    animations = runpy.run_path(generator, run_name="__main__")["animations"]
    makefile = Path("Makefile").read_text(encoding="utf-8")
    schedule = {}
    for name, step in re.findall(r"^pdf/(\w+)_(\d+)\.pdf : ", makefile, re.MULTILINE):
        schedule.setdefault(name, []).append(int(step))
    if len(animations) != 19 or list(schedule) != list(animations):
        raise ValueError("The generated Makefile must cover all 19 author series in order")

    frames = Path("artifacts/frames")
    frames.mkdir(parents=True, exist_ok=True)
    cases = []
    order = [item[0] for item in plan["series"]] if plan else list(animations)
    if plan and (plan["target"] + " : " not in makefile or set(order) != set(animations)):
        raise ValueError("AI plan does not cover the Makefile target")
    for name in order:
        config = animations[name]
        numerical = config["type"] == "numerical"
        function = "make_numerical_tex_string" if numerical else "make_arithmetic_tex_string"
        excluded = {"type", "transposed" if numerical else "mode"}
        kwargs = {k.replace("-", "_"): v for k, v in config.items() if k not in excluded}
        expected = None
        for step in schedule[name]:
            # The Makefile starts a new Python process per frame. Reload the
            # author script each time to preserve its own NumPy seed reset.
            generate = runpy.run_path(renderer)[function]
            tex = generate(step, **kwargs)
            result = _read_output(tex, step, numerical)
            if expected is not None and result != expected:
                raise ValueError(f"{name} output changed at step {step}")
            expected = result
            (frames / f"{name}_{step:02d}.tex").write_bytes(tex)
        size, matrix = expected
        if schedule[name] != list(range(size ** 2)):
            raise ValueError(f"{name} does not visit every output cell once in order")
        cases.append({"name": name, "frames": len(schedule[name]), "size": size, "matrix": matrix})
        print(f"{name}: {size}x{size}, {len(schedule[name])} TeX frames", flush=True)
    cases.sort(key=lambda case: list(animations).index(case["name"]))
    (frames.parent / "author.json").write_text(
        json.dumps({"cases": cases}, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
