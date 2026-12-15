"""Vector figures drawn from computed monthly paths and sample definitions."""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import tomli


class Canvas:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.commands = []
        self.images = []

    def image(self, x, y, width, height, indices, palette):
        """Place an indexed raster; `indices` is a uint8 array (rows from the top), `palette` has 256 RGB triples."""
        rows, columns = indices.shape
        self.images.append((rows, columns, zlib.compress(np.ascontiguousarray(indices, dtype=np.uint8).tobytes()),
                            bytes(np.asarray(palette, dtype=np.uint8).reshape(-1)).hex()))
        self.commands.append(f"q {width:.3f} 0 0 {height:.3f} {x:.3f} {y:.3f} cm /Im{len(self.images)} Do Q")

    def text(self, x, y, text, size=8):
        text = str(text).replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")
        self.commands.append(f"0 0 0 rg BT /F1 {size} Tf {x:.3f} {y:.3f} Td ({text}) Tj ET")

    def line(self, points, color=(0, 0, 0), weight=.8):
        if not points:
            return
        self.commands.append(" ".join(map(str, color)) + f" RG {weight} w")
        self.commands.append(f"{points[0][0]:.3f} {points[0][1]:.3f} m " + " ".join(f"{x:.3f} {y:.3f} l" for x, y in points[1:]) + " S")

    def save(self, path):
        drawing = "\n".join(self.commands).encode("ascii")
        extra = [f"<< /Type /XObject /Subtype /Image /Width {columns} /Height {rows} /BitsPerComponent 8 "
                 f"/ColorSpace [/Indexed /DeviceRGB 255 <{palette}>] /Filter /FlateDecode /Length {len(body)} >>\nstream\n".encode() + body + b"\nendstream"
                 for rows, columns, body, palette in self.images]
        names = "".join(f"/Im{number} {5+number} 0 R " for number in range(1, len(extra)+1))
        objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                   f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width} {self.height}] /Resources << /Font << /F1 4 0 R >> /XObject << {names}>> >> /Contents 5 0 R >>".encode(),
                   b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
                   f"<< /Length {len(drawing)} >>\nstream\n".encode() + drawing + b"\nendstream", *extra]
        data, offsets = bytearray(b"%PDF-1.4\n"), [0]
        for index, obj in enumerate(objects, 1):
            offsets.append(len(data))
            data.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
        start = len(data)
        data.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
        for offset in offsets[1:]:
            data.extend(f"{offset:010} 00000 n \n".encode())
        data.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
        path.write_bytes(data)


def net_difference(frame, scenario, width):
    frame = frame.loc[frame.scenario.eq(scenario) & frame.width.isin([0, width])]
    if frame.duplicated(["yyyymm", "width"]).any():
        raise ValueError("Repeated figure month-width key")
    wide = frame.pivot(index="yyyymm", columns="width", values="net_return").sort_index()
    if set(wide) != {0, width} or wide.isna().any().any():
        raise ValueError("Figure needs paired monthly paths")
    return (wide[width]-wide[0])*10000


def panel(canvas, series, bounds, title, split=None, companions=()):
    x, y, width, height = bounds
    values = series.to_numpy()
    if not np.isfinite(values).all() or len(values) < 2:
        raise ValueError("Figure needs finite observations")
    all_values = np.concatenate([values, *[data.to_numpy() for data, color in companions]])
    lo, hi = min(0, all_values.min()), max(0, all_values.max())
    margin = max((hi-lo)*.08, 1)
    lo, hi = lo-margin, hi+margin
    points = [(x+i*width/(len(values)-1), y+(value-lo)/(hi-lo)*height) for i, value in enumerate(values)]
    canvas.line([(x, y+height), (x, y), (x+width, y)])
    canvas.line([(x, y-lo/(hi-lo)*height), (x+width, y-lo/(hi-lo)*height)], (.6, .6, .6), .4)
    if split is None:
        canvas.line(points, (.95, .45, .05))
    else:
        count = int((series.index < split).sum())
        canvas.line(points[:count], (.12, .47, .70))
        canvas.line(points[max(0, count-1):], (.95, .45, .05))
    for data, color in companions:
        if not data.index.equals(series.index) or not np.isfinite(data).all():
            raise ValueError("Figure curves have different keys or nonfinite values")
        canvas.line([(x+i*width/(len(data)-1), y+(value-lo)*height/(hi-lo)) for i, value in enumerate(data)], color)
    for fraction in (0, .5, 1):
        canvas.text(x-30, y+fraction*height-2, f"{lo+(hi-lo)*fraction:.0f}", 7)
    canvas.text(x, y+height+12, title)
    canvas.text(x, y-14, str(series.index[0])[:4], 7)
    canvas.text(x+width-20, y-14, str(series.index[-1])[:4], 7)


def paths(root, output):
    selection = json.loads(Path("results/buffer/selected_width.json").read_text())
    width = selection["rebuilt_pool43"]["maximum_mean"]
    validation = net_difference(pd.read_csv("results/buffer/validation_monthly.csv"), "rebuilt_pool43", width)
    evaluation = net_difference(pd.read_csv("results/oos/evaluation_monthly.csv"), "primary", width)
    combined = pd.concat([validation, evaluation])
    months = pd.PeriodIndex(combined.index.astype(str), freq="M")
    expected = pd.period_range(months.min(), months.max(), freq="M")
    if not months.equals(expected):
        raise ValueError("Cumulative figure months are not consecutive")
    canvas = Canvas(468, 194)
    panel(canvas, combined.cumsum(), (42, 36, 240, 125), "A  Validation and evaluation", evaluation.index[0])
    panel(canvas, evaluation.cumsum(), (335, 36, 120, 125), "B  Evaluation")
    canvas.text(42, 12, "Cumulative net difference (basis points)")
    canvas.save(output)


def timeline(root, output):
    with (root / "config/analysis_settings.toml").open("rb") as stream:
        months = tomli.load(stream)["months"]
    canvas = Canvas(468, 240)
    first, last = months["sample_start"]//100, months["evaluation_end"]//100+1
    canvas.line([(150, 25), (450, 25)])
    def coordinate(key):
        return 150 + 300*(key//100 + (key%100-1)/12-first)/(last-first)
    definitions = [("Authors' archive", months['sample_start'], months['validation_end']),
                   ("Replication sample", months['training_start'], months['validation_end']),
                   ("q-factor regressions", 196701, 202012), ("Principal components", 197307, months['validation_end']),
                   ("Rebuilt factors", months['sample_start'], months['evaluation_end'])]
    for index, (label, start, end) in enumerate(definitions):
        y = 205-index*32
        canvas.text(5, y-2, label, 7)
        canvas.line([(coordinate(start), y), (coordinate(end)+300/(12*(last-first)), y)], (.6,.6,.6), 12)
    y=45
    canvas.text(5,y-2,'Extension samples',7)
    for period, color in zip(('training','validation','evaluation'), ((.9,.5,.1),(.95,.75,.4),(.8,.4,.4))):
        start,end=months[f'{period}_start'],months[f'{period}_end']
        canvas.line([(coordinate(start),y),(coordinate(end)+300/(12*(last-first)),y)],color,12)
        canvas.text(coordinate(start),y+12,period,6)
    for year in range(1970,last,10):
        canvas.text(coordinate(year*100+1)-6,10,str(year),7)
    canvas.save(output)


def grids(output, sources=False):
    canvas = Canvas(468, 205)
    for index, period in enumerate(("training", "validation")):
        frame = pd.read_csv(f"results/buffer/{period}_grid.csv")
        rebuilt = frame.loc[frame.scenario.eq("rebuilt_pool43")].set_index("width").sort_index()
        series = rebuilt.net_delta_bps
        if sources:
            archive = frame.loc[frame.scenario.eq("archive_pool43")].set_index("width").net_delta_bps.sort_index()
            companions = [(archive, (.12, .47, .7))]
        else:
            companions = [(rebuilt.gross_delta_bps, (.12, .47, .7)), (rebuilt.net_delta_bps-rebuilt.gross_delta_bps, (.2, .6, .2))]
        panel(canvas, series, (40+230*index, 40, 185, 125), period.title()+" differences", companions=companions)
    canvas.text(40, 12, "Width grid; monthly difference in basis points")
    canvas.save(output)


def width_choices(output):
    frame = pd.read_csv("results/buffer/walk_forward_choices.csv")
    canvas = Canvas(468, 205)
    for index, source in enumerate(("rebuilt", "archive")):
        selected = frame.loc[frame.source.eq(source) & frame.pool.eq("pool43") & frame.cost_bps.eq(10) & frame.window.eq("expanding")].set_index("year").width.sort_index()
        rolling = frame.loc[frame.source.eq(source) & frame.pool.eq("pool43") & frame.cost_bps.eq(10) & frame.window.eq("rolling")].set_index("year").width.sort_index()
        panel(canvas, selected, (40+230*index, 40, 185, 125), source.title()+" width choices", companions=[(rolling,(.12,.47,.7))])
    canvas.text(40,12,'Orange: expanding. Blue: rolling window.',7)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    paths(args.root, Path("paper_build/figures/figF1_oos_paths.pdf"))
    timeline(args.root, Path("paper_build/figures/timeline.pdf"))
    from .plots import band, gap, grids, heat, profile
    grids(Path("paper_build/figures/figE1_grid.pdf"))
    grids(Path("paper_build/figures/figE4_sources.pdf"), sources=True)
    heat(Path('paper_build/figures/figE3_heat.pdf'))
    band(Path('paper_build/figures/figF3_band.pdf'))
    gap(Path('paper_build/figures/figE6_gap.pdf'))
    profile(Path('paper_build/figures/figE7_profile.pdf'))
    width_choices(Path("paper_build/figures/figF4_wfk.pdf"))


if __name__ == "__main__":
    main()
