"""Offline documentation integrity tests; no browser or network dependency."""
from html.parser import HTMLParser
import json
from pathlib import Path
import unittest
from urllib.parse import urlsplit

from resilience_lab.graph import GraphScenario, graph_report, verify_graph
from resilience_lab.graph_view import graph_dashboard

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.titles = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "h1":
            self.titles += 1
        for attr in ("href", "src"):
            if attr in attrs:
                self.links.append(attrs[attr])


class DocsTests(unittest.TestCase):
    def test_internal_links_and_document_landmarks(self):
        page = Page()
        page.feed((DOCS / "index.html").read_text())
        self.assertEqual(page.titles, 1)
        self.assertEqual(len(set(page.ids)), len(page.ids))
        self.assertIn("main", page.ids)
        for link in page.links:
            parts = urlsplit(link)
            if parts.scheme or parts.netloc:
                self.assertEqual(parts.scheme, "https")
                continue
            if parts.path:
                path = (DOCS / parts.path).resolve()
                self.assertTrue(path.is_relative_to(DOCS))
                self.assertTrue(path.is_file(), link)
            elif parts.fragment:
                self.assertIn(parts.fragment, page.ids)

    def test_example_evidence_and_dashboard_are_generated(self):
        report = json.loads((DOCS / "site-assets/graph-evidence.json").read_text())
        scenario = GraphScenario.read(json.loads((ROOT / "examples/resilience/shared-gateway.json").read_text()))
        self.assertTrue(verify_graph(report))
        self.assertEqual(report, graph_report(scenario))
        self.assertEqual((DOCS / "site-assets/graph-demo.html").read_text(), graph_dashboard(report))


if __name__ == "__main__":
    unittest.main()
