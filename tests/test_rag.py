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


def test_a_meme_of_another_language_is_left_out_unless_it_is_named(templates):
    cat = next(t for t in templates if t.slug == "cat")
    cat.language, cat.aliases = "pt", ["É tetra!"]
    index = Index(templates, embedder=WordEmbedder())

    def slugs(query, language):
        return [t.slug for t, _ in index.search(query, "when you cry", language=language)]

    assert slugs("quando piangi", "it") == ["dog"]
    assert slugs("quando piangi", "pt-BR") == slugs("quando piangi", "") == slugs("quando piangi", "italian")
    assert slugs("quando piangi", "pt")[0] == "cat"
    assert slugs("quello di e tetra", "it")[0] == "cat"
    assert slugs("la tetraggine", "it") == ["dog"]
