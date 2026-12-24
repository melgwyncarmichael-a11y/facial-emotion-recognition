"""Builds the shareable copy of the dashboard: one HTML file holding summary figures only.

Try a photo, Dataset and the blind-test page stay on the laptop, because they need the model or show the dataset.
"""
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB, OUT = ROOT / "web", ROOT / "linkedin" / "public" / "index.html"
KEPT_LOCAL = ("photo", "dataset")
SEARCH = ("A view-only dashboard for a facial emotion recognition project. Shows how four deep learning models compare, "
          "a confusion matrix, a slider for the confidence cut-off, a person-against-model score and what the results mean. "
          "Yellow and dark purple, with drawn faces.")


def snapshot(results, meaning, duel):
    """Only what the shared tabs show: no file names, single answers or checksums."""
    r = duel["result"]
    return {
        "results": {k: v for k, v in results.items() if k not in ("weights", "test_data")},
        "meaning": meaning,
        "challenge": {"ready": True, "result": {
            "total": r["total"],
            "title": f"I got {r['you']} of {r['total']}, the model got {r['model']}",
            "text": f"We were both right on {r['both_right']} and both wrong on {r['both_wrong']}. "
                    f"I alone was right on {r['only_you']}, the model alone on {r['only_model']}.",
        }},
    }


def swap(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected this once in the dashboard's files: {old}")
    return text.replace(old, new)


def page(data):
    html = (WEB / "index.html").read_text()
    for tab in KEPT_LOCAL:
        html = "".join(line for line in html.splitlines(True) if f'"#{tab}"' not in line and f'"tab-{tab}"' not in line)
    font = base64.b64encode((WEB / "fonts" / "figtree.woff2").read_bytes()).decode()
    css = swap((WEB / "style.css").read_text(), "url(fonts/figtree.woff2)", f"url(data:font/woff2;base64,{font})")
    html = swap(html, '<link rel="stylesheet" href="/static/style.css">', f"<style>\n:root {{ color-scheme: light; }}\n{css}</style>")
    html = swap(html, '<script src="/static/icons.js" defer></script>\n', "")
    html = swap(html, '<script src="/static/app.js" defer></script>\n', "")
    html = swap(html, "</title>", f'</title>\n<meta name="claude:search" content="{SEARCH}">')
    html = swap(html, "Runs only on this laptop", "Portfolio project, view only")
    scripts = [f"const SNAPSHOT = {json.dumps(data).replace('<', chr(92) + 'u003c')};"]
    scripts += [(WEB / name).read_text().replace('"use strict";\n', "") for name in ("icons.js", "app.js")]
    return swap(html, "</body>", "".join(f"<script>\n{s}\n</script>\n" for s in scripts) + "</body>")


def main(out=OUT):
    from app import create_app

    client = create_app().test_client()
    results, meaning, duel = (client.get(f"/api/{name}").get_json() for name in ("results", "meaning", "challenge"))
    if not (results["ready"] and meaning["ready"] and duel.get("result")):
        raise SystemExit("Train the models and finish the blind test first.")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(snapshot(results, meaning, duel)))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
