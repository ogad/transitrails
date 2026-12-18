#!/usr/bin/env python3
"""Serve the labeller and append each label to labels.csv.

Run from the site folder (the one holding index.html, manifest.json, frames/):
    python3 serve.py            # macOS/Linux; opens the browser
    python serve.py --no-open   # e.g. Termux on Android
Labels are written to labels.csv in that folder; reopening the page resumes
at the first unlabelled frame.
"""
import argparse, csv, json, os, threading, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

OUT = "labels.csv"
COLS = ["png", "file", "pos", "index", "label", "tags", "seconds", "utc"]

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--no-open", action="store_true")
a = ap.parse_args()


class H(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/label":
            return self.send_error(404)
        rec = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(COLS)
            w.writerow([rec.get(k, "") for k in COLS])
            fh.flush()
            os.fsync(fh.fileno())
        self.send_response(204)
        self.end_headers()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass


url = f"http://127.0.0.1:{a.port}/"
srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
print(f"labeller at {url}  (labels -> {os.path.abspath(OUT)}; Ctrl-C to stop)")
if not a.no_open:
    threading.Timer(0.5, webbrowser.open, [url]).start()
srv.serve_forever()
