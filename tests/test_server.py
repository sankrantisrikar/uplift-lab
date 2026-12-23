import json
import urllib.error
import urllib.request

import pytest


def fetch(link, path):
    try:
        with urllib.request.urlopen(link + path, timeout=60) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_serves_the_page_and_a_run(link):
    assert b"Uplift Lab" in fetch(link, "")[1]
    status, body = fetch(link, "api/run?scenario=flat&n=2000&seed=3")
    assert status == 200 and len(json.loads(body)["models"]["DR"]["gain"]) == 51


@pytest.mark.parametrize("query", [
    "", "scenario=nope&n=2000&seed=1", "scenario=flat&n=999999999&seed=1", "scenario=flat&n=2000&seed=-1",
    "scenario=flat&n=abc&seed=1", "scenario=flat&n=2000",
])
def test_bad_requests_get_a_clear_error(link, query):
    status, body = fetch(link, "api/run?" + query)
    assert status == 400 and json.loads(body)["error"]


@pytest.mark.parametrize("path", ["../server.py", "%2e%2e/server.py", "/etc/passwd", "missing.js", "static"])
def test_files_outside_the_page_are_not_served(link, path):
    assert fetch(link, path)[0] == 404
