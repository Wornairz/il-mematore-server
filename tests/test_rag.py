from conftest import WordEmbedder
from mematore.rag import Index


def found(templates, query, english=""):
    return Index(templates, embedder=WordEmbedder()).search(query, english, 1)[0][0].slug


def test_a_template_is_found_by_the_english_request(templates):
    assert found(templates, "quando tutto brucia", "when everything burns") == "dog"


def test_a_template_is_found_by_its_original_name_even_if_the_translation_says_nothing(templates):
    cat = next(t for t in templates if t.slug == "cat")
    cat.aliases = ["gatto che piange"]
    assert found(templates, "il gatto che piange", "sad animal") == "cat"


def test_the_english_request_can_be_left_out(templates):
    assert found(templates, "when everything burns") == "dog"
