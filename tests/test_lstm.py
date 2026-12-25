from __future__ import annotations

import numpy as np
import pytest

from pumpwatch import lstm


def toy(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Sequences whose label is whether the last reading of the first sensor jumped up."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.1, size=(n, 6, 2)).astype(np.float32)
    y = (rng.random(n) < 0.3).astype(np.float32)
    x[y == 1, -1, 0] += 2.0
    return x, y


def test_the_lstm_learns_a_pattern_at_the_end_of_the_sequence() -> None:
    x, y = toy()
    model = lstm.train(x, y, seed=0, epochs=15, batch_size=32, learning_rate=1e-2, hidden=8)

    test_x, test_y = toy(seed=1)
    probabilities = lstm.predict(model, test_x)

    assert probabilities.shape == (len(test_x),)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert ((probabilities > 0.5) == (test_y == 1)).mean() > 0.95


def test_training_is_reproducible_with_the_same_seed() -> None:
    x, y = toy(n=120)

    first = lstm.predict(lstm.train(x, y, seed=3, epochs=2, hidden=4), x)
    second = lstm.predict(lstm.train(x, y, seed=3, epochs=2, hidden=4), x)

    np.testing.assert_array_equal(first, second)


def test_training_needs_sequences_and_both_classes() -> None:
    x, y = toy(n=20)
    with pytest.raises(ValueError, match="samples, steps, features"):
        lstm.train(x[:, :, 0], y, seed=0)
    with pytest.raises(ValueError, match="both classes"):
        lstm.train(x, np.zeros(len(x), dtype=np.float32), seed=0)


def test_predict_on_no_sequences_returns_an_empty_array() -> None:
    x, y = toy(n=40)
    model = lstm.train(x, y, seed=0, epochs=1, hidden=4)

    assert lstm.predict(model, x[:0]).shape == (0,)
