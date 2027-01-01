"""Validate the published manuscript HTML, data and PNG plates."""

import csv
from html import unescape
from html.parser import HTMLParser
import re
from urllib.parse import unquote

from PIL import Image
import pytest

from module3 import manuscript_data as data
from module3 import manuscript_figures as figures


def read(name):
    path = data.OUT/name
    assert path.is_file() and 0 < path.stat().st_size < 500_000
    with path.open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    assert all(value.lower() not in {"nan","inf","-inf","infinity","-infinity"}
               for row in rows for value in row.values())
    return rows


def test_manuscript_data():
    benchmark,spatial,ablation = map(read,data.FILES)
    for dataset,n in (("march2024",312),("spatial2024",71)):
        block = [r for r in benchmark if r["dataset"]==dataset and r["domain"]=="common_fhs"]
        assert {int(r["windows"]) for r in block}=={n}
        assert len({r["model"] for r in block})==11 and len(block)==33
        for p in ("day","night","macro"):
            rows = [r for r in block if r["phase"]==p]
            assert len({(r["eligible"],r["all_ref"]) for r in rows})==1
            assert next(r for r in rows if r["model"]=="CPST-Fire")["all_f1_draws_valid"]
    assert {r["unit"] for r in spatial}=={"window","grid","region"}
    assert sum(r["unit"]=="window" for r in spatial)==312+71+18+42
    assert {r["type"] for r in ablation}>={"progression","rmse","pr_auc","paired_ci"}


@pytest.mark.parametrize("name",figures.FILES)
def test_manuscript_png(name):
    path = figures.OUT/name
    assert path.is_file() and 0 < path.stat().st_size < 950_000
    with Image.open(path) as image:
        assert image.format=="PNG"
        assert image.info["dpi"]==pytest.approx((600,600),rel=0,abs=.02)
        assert image.width==int(183/25.4*600)
        assert int(115/25.4*600)<=image.height<=int(218/25.4*600)
        rgb = image.convert("RGB")
        assert all(rgb.getpixel((x,y))==(255,255,255)
                   for x in (0,image.width-1) for y in (0,image.height-1))


def test_manuscript_html():
    path = figures.OUT.parent / "fy4b_causal_fire_manuscript.html"
    assert path.is_file(), path
    assert path.stat().st_size < 250_000, path.stat().st_size
    html = path.read_text(encoding="utf-8")

    class Elements(HTMLParser):
        def __init__(self):
            super().__init__()
            self.article = ""
            self.tags = []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "article":
                self.article = attrs.get("id", "")
            self.tags.append((self.article, tag, attrs))

        def handle_endtag(self, tag):
            if tag == "article":
                self.article = ""

    elements = Elements()
    elements.feed(html)
    elements.close()
    tags = elements.tags
    figure_paths = {f"figures/{name}" for name in figures.FILES}
    assert len(figure_paths) == 9
    missing_files = {name for name in figure_paths if not (path.parent / name).is_file()}
    assert not missing_files, sorted(missing_files)
    for view, destination in (("en-top", "zh-CN"), ("zh-top", "en")):
        article = re.search(rf'<article id="{view}"(?:\s[^>]*)?>.*?</article>', html, re.S)
        assert article is not None, view
        assert any(scope == view and tag == "button" and attrs.get("data-switch") == destination
                   for scope, tag, attrs in tags), f"Missing language switch in {view}"
        images = [attrs["src"] for scope, tag, attrs in tags if scope == view and tag == "img"]
        assert images == [f"figures/{name}" for name in figures.FILES], view
        numbers = [attrs["id"] for scope, tag, attrs in tags if scope == view and tag == "figure"]
        assert numbers == [f"{view[:2]}-fig{n}" for n in range(1, 10)], view
        if view == "en-top":
            english = article.group()
    assert any(tag == "dialog" and attrs.get("id") == "viewer" for _, tag, attrs in tags)

    highlights = re.search(r'<section\b[^>]*\baria-label="Highlights"[^>]*>(.*?)</section>', english, re.S)
    assert highlights is not None, "Missing English Highlights"
    items = re.findall(r"<li\b[^>]*>(.*?)</li>", highlights[1], re.S)
    assert len(items) == 5, f"English Highlights has {len(items)} items"
    lines = [unescape(re.sub(r"<[^>]*>", "", item)).strip() for item in items]
    too_long = [(i, len(line), line) for i, line in enumerate(lines, 1) if len(line) > 85]
    assert not too_long, too_long

    ids = {attrs["id"] for _, _, attrs in tags if "id" in attrs}
    refs = {f"{prefix}{i}" for prefix in ("ref", "zref") for i in range(1, 36)}
    targets = {unquote(attrs["href"][1:]) for _, _, attrs in tags
               if (attrs.get("href") or "").startswith("#")}
    assert refs <= ids, f"Missing reference IDs: {sorted(refs - ids)}"
    assert targets <= ids, f"Broken internal anchors: {sorted(targets - ids)}"
    codes = re.findall(r"(?i:stage 5|stage 6|hole3_off|sun_d07|native 2026|\br21\b|\br46\b)|\bFINAL\b", html)
    assert not codes, f"Internal codes: {sorted(set(codes))}"

    march = {row["model"]: row for row in read("fhs_march2024_benchmark.csv")
             if (row["dataset"], row["domain"], row["phase"]) == ("march2024", "common_fhs", "macro")}
    blind = {row["phase"]: row for row in read("ablation_summary.csv")
             if (row["type"], row["dataset"], row["model"]) == ("progression", "final_blind", data.PROGRESSION[-1])}
    expected = {
        f"{float(march[model][field]):.4f}"
        for model in ("CPST-Fire", "FY-4B FHS")
        for field in ("all_f1", "cell_all_f1", "op_ge10_f1")
    }
    for phase, fields in (
        ("macro", ("all_f1", "cell_all_f1")),
        ("day", ("all_f1", "op_ge10_f1")),
        ("night", ("all_f1", "op_ge3_f1", "op_ge10_f1")),
    ):
        expected.update(f"{float(blind[phase][field]):.4f}" for field in fields)
    audit = next(row for row in read(data.SOURCE / "stage6b_multisensor_audit.csv")
                 if (row["dataset"], row["scheme"], row["model"], row["phase"],
                     row["stratum"], row["radius"], row["seconds"])
                 == ("final_blind", "fixed", data.CPST, "pooled", "unknown", "1", "3600"))
    expected.add(f"{float(audit['audited_precision_1h']):.1%}")
    numbers = set(re.findall(r"(?<![\d.])\d+\.\d+%?", html))
    assert expected <= numbers, f"Missing locked metrics: {sorted(expected - numbers)}"
