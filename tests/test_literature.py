import pytest
import requests

from agents import paper_search as ps


WORK = {
    "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/x", "title": "Paper One", "publication_year": 2023,
    "authorships": [{"author": {"display_name": "A. Author"}}, {"author": {"display_name": None}}],
    "abstract_inverted_index": {"world": [1], "hello": [0]},
    "open_access": {"is_oa": True},
    "best_oa_location": {"pdf_url": "https://x/p.pdf", "landing_page_url": "https://x/p"},
}


def test_reconstruct_abstract():
    assert ps.reconstruct_abstract({"world": [1], "hello": [0]}) == "hello world"
    assert ps.reconstruct_abstract(None) == ""


def test_parse_work_and_missing_metadata():
    p = ps.parse_work(WORK)
    assert p["title"] == "Paper One" and p["authors"] == ["A. Author"] and p["oa_pdf_url"] == "https://x/p.pdf"
    assert p["pdf_status"] == "not_attempted"  # never claims a PDF before verifying
    bare = ps.parse_work({"id": "W2", "title": "No meta"})
    assert bare["abstract"] == "Not available" and bare["oa_pdf_url"] is None and bare["authors"] == []
    assert ps.parse_work({"id": "W3"}) is None


def test_dedupe():
    a = ps.parse_work(WORK)
    b = dict(a, openalex_id="https://openalex.org/W9")  # same title, different id
    c = ps.parse_work({"id": "W5", "title": "Other"})
    assert len(ps.dedupe([a, b, c, dict(c)])) == 2


class FakeResp:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code, self._p, self.content = status, payload, content

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


class FakeSession:
    def __init__(self, resp):
        self.resp = resp

    def get(self, *a, **k):
        if isinstance(self.resp, Exception):
            raise self.resp
        return self.resp


def test_search_ok_and_prefers_pdf():
    no_pdf = {"id": "W2", "title": "Zzz", "open_access": {}}
    papers = ps.search_papers("q", 5, session=FakeSession(FakeResp(payload={"results": [no_pdf, WORK]})))
    assert papers[0]["title"] == "Paper One"


def test_search_api_failure(monkeypatch):
    monkeypatch.setattr(ps.time, "sleep", lambda s: None)
    with pytest.raises(ps.PaperSearchError):
        ps.search_papers("q", session=FakeSession(requests.ConnectionError("down")))
    with pytest.raises(ps.PaperSearchError):
        ps.search_papers("  ")


def test_download_pdf_states(tmp_path):
    p = ps.parse_work(WORK)
    ok = ps.download_pdf(dict(p), tmp_path, FakeSession(FakeResp(content=b"%PDF-1.4 data")))
    assert ok["pdf_status"] == "downloaded" and (tmp_path / (ps._safe_name(p) + ".pdf")).exists()
    html = ps.download_pdf(dict(p), tmp_path, FakeSession(FakeResp(content=b"<html>paywall</html>")))
    assert html["pdf_status"] == "failed" and html["pdf_path"] is None
    err = ps.download_pdf(dict(p), tmp_path, FakeSession(FakeResp(status=403)))
    assert err["pdf_status"] == "failed"
    none = ps.download_pdf(ps.parse_work({"id": "W7", "title": "T"}), tmp_path)
    assert none["pdf_status"] == "no_open_pdf"


def test_save_load(tmp_path):
    f = tmp_path / "papers.json"
    ps.save_papers([ps.parse_work(WORK)], f)
    assert ps.load_papers(f)[0]["title"] == "Paper One"
    assert ps.load_papers(tmp_path / "missing.json") == []
