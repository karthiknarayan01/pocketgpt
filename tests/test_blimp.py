import json
import math

import pytest
import torch

from pocketgpt.bigram import BigramLanguageModel
from pocketgpt.blimp import SENTENCE_PREFIX, MinimalPair, load_pairs, score_pairs, sentence_log_probs
from pocketgpt.tokenizer import ByteTokenizer
from pocketgpt.transformer import TransformerLanguageModel

TOKENIZER = ByteTokenizer()
CPU = torch.device("cpu")


def make_transformer():
    torch.manual_seed(0)
    return TransformerLanguageModel(vocab_size=256, embedding_dim=16, num_heads=2, context_length=64).eval()


def test_load_pairs_reads_uid_or_falls_back_to_the_file_name(tmp_path):
    (tmp_path / "agreement.jsonl").write_text(
        json.dumps({"sentence_good": "A b.", "sentence_bad": "A c.", "UID": "agreement_1", "field": "syntax"}) + "\n"
    )
    (tmp_path / "turn_taking.jsonl").write_text(json.dumps({"sentence_good": "Hi.", "sentence_bad": "Ho."}) + "\n\n")
    pairs = load_pairs(tmp_path)
    assert pairs == [MinimalPair("agreement_1", "A b.", "A c."), MinimalPair("turn_taking", "Hi.", "Ho.")]


def test_an_empty_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        load_pairs(tmp_path)


def test_sentence_total_is_the_sum_of_each_bytes_log_probability():
    model = make_transformer()
    sentence = "The cat."
    total = sentence_log_probs(model, [sentence], TOKENIZER, CPU, context_length=64, batch_size=8)[0]

    ids = TOKENIZER.encode(SENTENCE_PREFIX + sentence)
    by_hand = 0.0
    for i in range(1, len(ids)):
        logits, _ = model(torch.tensor([ids[:i]]))
        by_hand += torch.log_softmax(logits[0, -1], dim=-1)[ids[i]].item()
    assert total.item() == pytest.approx(by_hand, abs=1e-4)


def test_padding_in_a_batch_does_not_change_any_score():
    model = make_transformer()
    sentences = ["Hi.", "The dogs bark at night.", "Yes."]
    together = sentence_log_probs(model, sentences, TOKENIZER, CPU, context_length=64, batch_size=8)
    one_by_one = torch.cat([sentence_log_probs(model, [s], TOKENIZER, CPU, 64, 1) for s in sentences])
    assert torch.allclose(together, one_by_one, atol=1e-4)


def test_too_long_a_sentence_is_an_error():
    with pytest.raises(ValueError):
        sentence_log_probs(make_transformer(), ["x" * 100], TOKENIZER, CPU, context_length=64, batch_size=8)


def test_a_model_that_prefers_the_good_sentence_gets_the_pair_right():
    # Hand-set a bigram model: after "a" it strongly expects "b", and finds
    # "c" very unlikely. So "ab" should beat "ac".
    model = BigramLanguageModel(vocab_size=256, embedding_dim=256)
    with torch.no_grad():
        model.token_embedding.weight.copy_(torch.eye(256))
        model.unembedding.weight.zero_()
        model.unembedding.weight[ord("b"), ord("a")] = 5.0
        model.unembedding.weight[ord("c"), ord("a")] = -5.0
    pairs = [MinimalPair("p1", "ab", "ac"), MinimalPair("p1", "ac", "ab")]
    result = score_pairs(model, pairs, TOKENIZER, CPU, context_length=8)
    assert result["paradigms"] == {"p1": 0.5}


def test_the_average_counts_every_paradigm_equally():
    # Paradigm "big" has 3 pairs, all right. Paradigm "small" has 1 pair,
    # wrong. Averaging over pairs would give 75%. Averaging over paradigms,
    # as BabyLM does, gives 50%.
    model = BigramLanguageModel(vocab_size=256, embedding_dim=256)
    with torch.no_grad():
        model.token_embedding.weight.copy_(torch.eye(256))
        model.unembedding.weight.zero_()
        model.unembedding.weight[ord("b"), ord("a")] = 5.0
    pairs = [MinimalPair("big", "ab", "ac")] * 3 + [MinimalPair("small", "ac", "ab")]
    result = score_pairs(model, pairs, TOKENIZER, CPU, context_length=8)
    assert result["paradigms"] == {"big": 1.0, "small": 0.0}
    assert result["average"] == 0.5
    assert result["pairs"] == 4


def test_a_model_that_knows_nothing_ties_every_pair_and_gets_none_right():
    # With all-zero output weights every byte gets probability 1/256, so
    # two sentences of the same length tie. A tie doesn't count as right.
    model = BigramLanguageModel(vocab_size=256, embedding_dim=8)
    with torch.no_grad():
        model.unembedding.weight.zero_()
    totals = sentence_log_probs(model, ["ab", "ac"], TOKENIZER, CPU, context_length=8, batch_size=2)
    assert totals[0].item() == pytest.approx(2 * -math.log(256), abs=1e-4)
    result = score_pairs(model, [MinimalPair("p", "ab", "ac")], TOKENIZER, CPU, context_length=8)
    assert result["average"] == 0.0
