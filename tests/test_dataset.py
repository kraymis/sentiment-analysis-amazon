import sys
sys.path.insert(0, "/content/sentiment-analysis-amazon/src")

from dataset import clean_text

def test_clean_text_strips_whitespace():
    assert clean_text("  hello   world  ") == "hello world"

def test_clean_text_removes_null_bytes():
    assert "\x00" not in clean_text("hello\x00world")

def test_clean_text_collapses_spaces():
    result = clean_text("too   many    spaces")
    assert "  " not in result

print("All tests passed!")
test_clean_text_strips_whitespace()
test_clean_text_removes_null_bytes()
test_clean_text_collapses_spaces()
