from hds.data.ragtruth import label_sentences, resolve_spans, sentence_spans, token_indices


def test_sentence_spans():
    text = "It was completed in 1889. It is 330 metres tall!\nDesigned by Koechlin"
    got = [text[s:e] for s, e in sentence_spans(text)]
    assert got == ["It was completed in 1889.", "It is 330 metres tall!", "Designed by Koechlin"]


def test_resolve_spans_fixes_shifted_offsets():
    resp = "The tower opened in 1887 in Paris."
    exact = {"start": 20, "end": 24, "text": "1887"}
    shifted = {"start": 22, "end": 26, "text": "1887"}       # off by two characters
    assert resolve_spans(resp, [exact, shifted]) == [(20, 24), (20, 24)]


def test_label_sentences_uses_overlap():
    resp = "Completed in 1889. Designed by Eiffel himself. Tallest until 1950."
    spans = resolve_spans(resp, [{"start": 0, "end": 0, "text": "Eiffel himself"}])
    labels = [s["label"] for s in label_sentences(resp, spans)]
    assert labels == [0, 1, 0]


def test_token_indices():
    # prompt "Q?\n" (3 chars, 2 tokens) then response "Yes it is." tokens
    offsets = [(0, 2), (2, 3), (3, 6), (6, 9), (9, 12), (12, 13)]
    base, n_prompt = 3, 2
    assert token_indices(offsets, base, 0, 3, n_prompt) == [2]          # "Yes"
    assert token_indices(offsets, base, 4, 10, n_prompt) == [3, 4, 5]   # "it is."
