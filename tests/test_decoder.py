"""Tests for the Reed-Solomon decoder (errors and erasures)."""

import random

import pytest
import reedsolo

from rs import decoder, encoder, gf256, poly

SEED = 20260104

# "HELLO WORLD", version 1-M, from the Thonky QR code tutorial.
HELLO_MESSAGE = [32, 91, 11, 120, 209, 114, 220, 77]
HELLO_MESSAGE += [67, 64, 236, 17, 236, 17, 236, 17]


def corrupt(word, positions, rng):
    """Change the symbol at each position to a different random value."""
    damaged = list(word)
    for i in positions:
        damaged[i] ^= rng.randrange(1, 256)
    return damaged


def random_codeword(rng, n, n_parity):
    message = [rng.randrange(256) for _ in range(n - n_parity)]
    return encoder.encode(message, n_parity)


def locator(roots):
    """Product of (1 - b*z) over the given field elements b."""
    result = [1]
    for b in roots:
        result = poly.mul(result, [b, 1])
    return result


# --- syndromes ------------------------------------------------------------


def test_syndromes_of_a_codeword_are_zero():
    codeword = encoder.encode(HELLO_MESSAGE, 10)
    assert decoder.syndromes(codeword, 10) == [0] * 10


def test_syndromes_of_a_single_error_are_a_geometric_sequence():
    codeword = encoder.encode(HELLO_MESSAGE, 10)
    codeword[3] ^= 77  # index 3 of 26 is the coefficient of x^22
    expected = [gf256.mul(77, gf256.pow(2, 22 * i)) for i in range(10)]
    assert decoder.syndromes(codeword, 10) == expected


# --- Berlekamp-Massey -----------------------------------------------------


def test_shortest_recurrence_of_the_zero_sequence_is_trivial():
    assert decoder.berlekamp_massey([0, 0, 0, 0]) == ([1], 0)
    assert decoder.berlekamp_massey([]) == ([1], 0)


def test_late_nonzero_term_forces_a_long_recurrence():
    assert decoder.berlekamp_massey([0, 0, 5])[1] == 3


def test_recovers_the_locator_from_a_sum_of_geometric_sequences():
    rng = random.Random(SEED)
    for _ in range(200):
        count = rng.randint(1, 12)
        bases = rng.sample(range(1, 256), count)
        weights = [rng.randrange(1, 256) for _ in bases]
        sequence = [0] * (2 * count + rng.randint(0, 3))
        for i in range(len(sequence)):
            for b, w in zip(bases, weights):
                sequence[i] ^= gf256.mul(w, gf256.pow(b, i))
        assert decoder.berlekamp_massey(sequence) == (locator(bases), count)


def test_recurrence_holds_for_arbitrary_sequences():
    rng = random.Random(SEED)
    for _ in range(500):
        # Small values with many zeros reach every branch of the algorithm.
        sequence = [rng.choice([0, 0, 1, rng.randrange(256)]) for _ in range(12)]
        connection, length = decoder.berlekamp_massey(sequence)
        coefficients = connection[::-1]
        assert coefficients[0] == 1
        assert poly.degree(connection) <= length
        for i in range(length, len(sequence)):
            total = 0
            for s, c in enumerate(coefficients):
                total ^= gf256.mul(c, sequence[i - s])
            assert total == 0


# --- Chien search ---------------------------------------------------------


def test_chien_search_finds_exactly_the_located_positions():
    rng = random.Random(SEED)
    for _ in range(100):
        n = rng.randint(1, 255)
        indices = sorted(rng.sample(range(n), rng.randint(0, min(n, 20))))
        bases = [gf256.pow(2, n - 1 - i) for i in indices]
        assert decoder.chien_search(locator(bases), n) == indices


def test_chien_search_ignores_roots_outside_the_codeword():
    # alpha^30 would label x^30, which a word of length 26 does not have.
    assert decoder.chien_search(locator([gf256.pow(2, 30)]), 26) == []


# --- decoding: errors -----------------------------------------------------


def test_undamaged_codeword_is_unchanged():
    codeword = encoder.encode(HELLO_MESSAGE, 10)
    assert decoder.decode(codeword, 10) == codeword


def test_corrects_every_possible_single_error():
    codeword = encoder.encode([10, 20, 30], 2)
    for position in range(5):
        for value in range(1, 256):
            damaged = list(codeword)
            damaged[position] ^= value
            assert decoder.decode(damaged, 2) == codeword


@pytest.mark.parametrize(("n", "n_parity"), [(26, 10), (26, 7), (100, 30), (255, 32)])
def test_corrects_up_to_t_errors(n, n_parity):
    rng = random.Random(SEED)
    for n_errors in range(n_parity // 2 + 1):
        for _ in range(10):
            codeword = random_codeword(rng, n, n_parity)
            damaged = corrupt(codeword, rng.sample(range(n), n_errors), rng)
            assert decoder.decode(damaged, n_parity) == codeword


# --- decoding: erasures ---------------------------------------------------


def test_corrects_as_many_erasures_as_parity_symbols():
    rng = random.Random(SEED)
    for n_erasures in range(11):
        codeword = random_codeword(rng, 26, 10)
        erasures = rng.sample(range(26), n_erasures)
        damaged = corrupt(codeword, erasures, rng)
        assert decoder.decode(damaged, 10, erasures) == codeword


def test_corrects_every_mix_up_to_the_capacity():
    rng = random.Random(SEED)
    for n_parity in (7, 10):
        for n_errors in range(n_parity // 2 + 1):
            for n_erasures in range(n_parity - 2 * n_errors + 1):
                for _ in range(5):
                    codeword = random_codeword(rng, 26, n_parity)
                    places = rng.sample(range(26), n_errors + n_erasures)
                    damaged = corrupt(codeword, places, rng)
                    erasures = places[:n_erasures]
                    assert decoder.decode(damaged, n_parity, erasures) == codeword


def test_erased_symbols_may_happen_to_be_correct():
    codeword = encoder.encode(HELLO_MESSAGE, 10)
    damaged = list(codeword)
    damaged[4] ^= 9
    assert decoder.decode(damaged, 10, [1, 2, 4, 25]) == codeword


def test_repeated_erasure_counts_once():
    codeword = encoder.encode(HELLO_MESSAGE, 2)
    damaged = list(codeword)
    damaged[4] ^= 9
    assert decoder.decode(damaged, 2, [4, 4, 4]) == codeword


def test_too_many_erasures_fail():
    codeword = encoder.encode(HELLO_MESSAGE, 4)
    with pytest.raises(decoder.DecodingError):
        decoder.decode(codeword, 4, range(5))


# --- decoding: beyond the capacity ----------------------------------------


@pytest.mark.parametrize("n_parity", [3, 4, 5])
def test_agrees_with_exhaustive_search(n_parity):
    """A k = 1 code has 256 codewords, so the right answer can be listed.

    The decoder must return the only codeword within 2*errors + erasures <=
    n_parity, and must fail when there is none.
    """
    rng = random.Random(SEED)
    n = n_parity + 1
    code = [encoder.encode([m], n_parity) for m in range(256)]
    outcomes = {"decoded": 0, "failed": 0}
    for _ in range(4000):
        if rng.random() < 0.5:
            received = [rng.randrange(256) for _ in range(n)]
        else:
            word = rng.choice(code)
            received = corrupt(word, rng.sample(range(n), rng.randint(0, n)), rng)
        erasures = set(rng.sample(range(n), rng.randint(0, n_parity)))
        radius = (n_parity - len(erasures)) // 2
        kept = [i for i in range(n) if i not in erasures]
        near = [c for c in code if sum(c[i] != received[i] for i in kept) <= radius]
        assert len(near) <= 1
        if near:
            assert decoder.decode(received, n_parity, erasures) == near[0]
            outcomes["decoded"] += 1
        else:
            with pytest.raises(decoder.DecodingError):
                decoder.decode(received, n_parity, erasures)
            outcomes["failed"] += 1
    assert min(outcomes.values()) > 200  # both outcomes were really exercised


def test_random_words_fail_or_give_a_nearby_codeword():
    rng = random.Random(SEED)
    n_decoded = 0
    for _ in range(5000):
        received = [rng.randrange(256) for _ in range(255)]
        try:
            result = decoder.decode(received, 4)
        except decoder.DecodingError:
            continue
        n_decoded += 1
        assert decoder.syndromes(result, 4) == [0] * 4
        assert sum(a != b for a, b in zip(received, result)) <= 2
    assert n_decoded > 0  # about half of all words are miscorrected here


# --- cross-check ----------------------------------------------------------


def test_agrees_with_reedsolo():
    rng = random.Random(SEED)
    for _ in range(200):
        n_parity = rng.randint(1, 40)
        n = rng.randint(n_parity + 1, 255)
        n_erasures = rng.randint(0, n_parity)
        n_errors = rng.randint(0, (n_parity - n_erasures) // 2)
        if n_errors + n_erasures > n:
            continue
        places = rng.sample(range(n), n_errors + n_erasures)
        erasures = places[:n_erasures]
        damaged = corrupt(random_codeword(rng, n, n_parity), places, rng)
        expected = reedsolo.RSCodec(n_parity).decode(bytes(damaged), erase_pos=erasures)
        assert decoder.decode(damaged, n_parity, erasures) == list(expected[1])


# --- invalid input --------------------------------------------------------


def test_accepts_bytes_and_does_not_modify_its_input():
    codeword = encoder.encode(HELLO_MESSAGE, 10)
    damaged = list(codeword)
    damaged[0] ^= 1
    copy = list(damaged)
    assert decoder.decode(damaged, 10) == codeword
    assert damaged == copy
    assert decoder.decode(bytes(damaged), 10) == codeword


@pytest.mark.parametrize("n_parity", [0, -1])
def test_needs_at_least_one_parity_symbol(n_parity):
    with pytest.raises(ValueError, match="parity"):
        decoder.decode([1, 2, 3], n_parity)


def test_word_must_be_longer_than_its_parity():
    with pytest.raises(ValueError, match="short"):
        decoder.decode([0, 0, 0, 0], 4)


def test_word_has_at_most_255_symbols():
    with pytest.raises(ValueError, match="255"):
        decoder.decode([0] * 256, 4)


@pytest.mark.parametrize("symbol", [-1, 256])
def test_symbols_outside_the_field_are_rejected(symbol):
    with pytest.raises(ValueError, match="symbol"):
        decoder.decode([0, 0, symbol], 2)


@pytest.mark.parametrize("index", [-1, 6])
def test_erasure_outside_the_word_is_rejected(index):
    with pytest.raises(ValueError, match="erasure"):
        decoder.decode([0] * 6, 2, [index])
