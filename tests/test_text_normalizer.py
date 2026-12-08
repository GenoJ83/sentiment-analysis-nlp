from src.domain_extensions.text_normalizer import normalize_social_text


def test_normalize_social_text():
    out = normalize_social_text("Sooooo good!!! Check https://example.com/a   now")
    assert out == "Soo good!! Check <URL> now"
