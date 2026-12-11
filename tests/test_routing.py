from app.graph.nodes import normalize_task, route_task

def test_normalize_exact_category():
    assert normalize_task("debug", "some request") == "debug"

def test_normalize_category_in_sentence():
    assert normalize_task("The correct category is review.", "review this") == "review"

def test_normalize_fallback_debug():
    assert normalize_task("not a valid answer", "I get a traceback") == "debug"

def test_normalize_fallback_generate():
    assert normalize_task("not a valid answer", "write a palindrome function") == "generate"

def test_route_task():
    assert route_task({"task": "explain"}) == "explain"

def test_route_unknown_defaults_to_generate():
    assert route_task({"task": "unknown"}) == "generate"
