from src.domain_extensions.aspect_sentiment import NegationAwareAspectAnalyzer


def test_negation_and_aspect_extraction():
    analyzer = NegationAwareAspectAnalyzer()
    assert analyzer.score_text("This app is not reliable") < 0
    aspects = analyzer.analyze_aspects(
        "The battery is excellent, but the screen is not great.",
        ["battery", "screen"],
    )
    assert aspects["battery"] > 0
    assert aspects["screen"] < 0
