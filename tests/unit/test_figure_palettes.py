"""README figures draw every quant, however many there are, cycling the palette past its end."""

import make_hero
import make_tradeoff
import matplotlib.pyplot as plt

_SCORE = {"estimate": 0.1, "low": 0.05, "high": 0.15}


def _results(n_quants: int) -> dict[str, object]:
    quants = [
        {
            "quant": {"name": f"q{i}"},
            "size_bytes": 2**30 * (i + 1),
            "scores": {"wikitext2": {"mean_kl": _SCORE, "same_top_p": _SCORE}},
        }
        for i in range(n_quants)
    ]
    return {
        "config": {"corpora": [{"name": "wikitext2"}], "reference": {"repo_id": "org/ref"}},
        "quants": quants,
        "floors": {"wikitext2": {"estimate": 0.01}},
        "reference_params": 2**32,
    }


def test_the_hero_panel_draws_more_quants_than_the_palette_holds() -> None:
    n_quants = len(make_hero._PALETTES["warm"]) + 2
    fig, axes = plt.subplots(1, 2)
    make_hero._panel(_results(n_quants), axes, make_hero._PALETTES["warm"], ("o", 1.0, 1.0))
    assert len(axes[0].containers) == n_quants
    plt.close(fig)


def test_the_hero_layer_strip_draws_every_quant() -> None:
    n_quants = len(make_hero._PALETTES["warm"]) + 2
    swap = {f"q{i}": {0: 0.1, 1: 0.2, 2: 0.3} for i in range(n_quants)}
    fig, ax = plt.subplots()
    make_hero._layers(swap, ax, make_hero._PALETTES["warm"], 1.0, 1.0)
    assert len(ax.get_lines()) == n_quants
    plt.close(fig)


def test_the_tradeoff_panel_draws_more_quants_than_the_palette_holds() -> None:
    n_quants = len(make_hero._PALETTES["warm"]) + 2
    fig, ax = plt.subplots()
    make_tradeoff._panel(_results(n_quants), ax, make_hero._PALETTES["warm"])
    assert len(ax.containers) == n_quants
    plt.close(fig)
