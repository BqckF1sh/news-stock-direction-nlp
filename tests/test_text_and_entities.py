from src.data.entity_matching import mentions
from src.data.text import clean, first_paragraph, lead


def test_clean_unescapes_entities():
    assert clean("Rosenblatt&#39;s  Hans\xa0Mosesmann ") == "Rosenblatt's Hans Mosesmann"


def test_first_paragraph_skips_short_lines():
    html = ("<p><strong>Key points</strong></p>"
            "<p><strong>Intel Corp</strong> (NASDAQ:<a href='x'>INTC</a>) shares rose after the "
            "company announced a new foundry customer.</p><p>Second paragraph.</p>")
    assert first_paragraph(html) == ("Intel Corp (NASDAQ:INTC) shares rose after the company "
                                     "announced a new foundry customer.")


def test_first_paragraph_without_p_tags():
    html = "Short line<br/>Micron shares jumped after the company raised its quarterly guidance.<br/>More"
    assert first_paragraph(html) == "Micron shares jumped after the company raised its quarterly guidance."
    assert first_paragraph("too short") == ""


def test_lead_prefers_summary_then_content():
    assert lead("Short summary.", "<p>" + "x" * 50 + "</p>") == ("Short summary.", "summary")
    assert lead(" ", "<p>" + "y" * 50 + "</p>") == ("y" * 50, "content")
    assert lead("", "") == ("", "none")


def test_mentions_aliases_and_word_boundaries():
    assert mentions("INTC", "Intel's foundry wins a customer")
    assert mentions("INTC", "INTEL shares climb")  # Name: Groß-/Kleinschreibung egal
    assert not mentions("INTC", "Intelligence agencies warn")
    assert mentions("MU", "MU stock jumps")
    assert not mentions("MU", "Mu Sigma raises funds")  # Ticker-Alias nur exakt
    assert mentions("AMD", "Advanced Micro Devices beats estimates")
    assert not mentions("AMD", "Amd is not the ticker spelling")
    assert mentions("META", "Facebook parent faces probe")
    assert not mentions("INTC", "NextEra's boss says AI will raise electric bills")


def test_meta_alias_exact_only():
    assert mentions("META", "Meta unveils new Llama model")
    assert not mentions("META", "A meta-analysis of chip demand")
    assert not mentions("META", "Update the meta description of the page")
    assert mentions("META", "Meta Platforms beats estimates")
