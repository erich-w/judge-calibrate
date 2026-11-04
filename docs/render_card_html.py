import pathlib
import sys

import markdown

src, dst = sys.argv[1], sys.argv[2]
body = markdown.markdown(pathlib.Path(src).read_text(encoding="utf-8"), extensions=["tables"])
css = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:980px;margin:24px auto;padding:0 24px;color:#1f2328;background:#fff;font-size:14px;line-height:1.5}
h1{font-size:24px;border-bottom:1px solid #d1d9e0;padding-bottom:6px} h2{font-size:19px;border-bottom:1px solid #d1d9e0;padding-bottom:4px;margin-top:22px} h3{font-size:15px}
table{border-collapse:collapse;margin:8px 0} td,th{border:1px solid #d1d9e0;padding:4px 10px;vertical-align:top} tr:nth-child(2n){background:#f6f8fa}
blockquote{border-left:4px solid #d1d9e0;margin:0;padding:2px 12px;color:#1f2328;background:#f6f8fa} code{background:#eff1f3;padding:1px 4px;border-radius:4px;font-size:12.5px}
"""
pathlib.Path(dst).write_text(
    f"<!doctype html><meta charset=utf-8><style>{css}</style>{body}", encoding="utf-8"
)
