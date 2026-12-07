from aedetect.preprocessing import (normalize_elongated, normalize_whitespace, remove_artefacts, remove_punctuation,
                                    clean_text)


def test_elongated_characters_are_shortened():
    assert normalize_elongated("sooooo baaad") == "soo baad"


def test_whitespace_is_collapsed():
    assert normalize_whitespace("  a \n\t b  ") == "a b"


def test_artefacts_removed_as_whole_words_only():
    assert normalize_whitespace(remove_artefacts("yn the yearly hwn", ["yn", "hwn"])) == "the yearly"


def test_punctuation_removed():
    assert remove_punctuation("rash, (severe)!") == "rash severe"


def test_full_cleaning_drops_stopwords_and_stems():
    out = clean_text("The patient was developing a severe rash after the treatment.")
    assert out.split() == ["patient", "develop", "sever", "rash", "treatment"]


def test_unstemmed_cleaning_keeps_full_words():
    assert clean_text("Patients developed rashes.", stem=False) == "patients developed rashes"
