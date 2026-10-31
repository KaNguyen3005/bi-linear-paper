from src.data.preprocessor import clean_text, tokenize

def test_clean_text_removes_excessive_whitespace():
    raw = "  Slide  bài giảng   rất   tốt! \n\t "
    cleaned = clean_text(raw)
    assert cleaned == "slide bài giảng rất tốt !"

def test_tokenize_returns_token_list():
    cleaned = "slide bài giảng rất tốt !"
    tokens = tokenize(cleaned)
    assert tokens == ["slide", "bài", "giảng", "rất", "tốt", "!"]

def test_tokenize_empty_string_returns_fallback():
    tokens = tokenize("   ")
    assert tokens == ["<unk>"]
