# Numeric parity

`fixtures.json` holds fixed inputs and the numbers an independent, earlier implementation of the same maths produced for them. `test_numeric_parity.py` feeds the inputs to the code in this repository and compares against those numbers.

| key | inputs | compared against |
| --- | --- | --- |
| `topk_kl` | teacher and student log-probs, `top_k` | per-position KL (atol 1e-5) and top-1 agreement |
| `bootstrap_mean_ci` | per-group sums and weights, seed | mean and 95% interval (atol 1e-9) |
| `paired_diff_ci` | two paired arms, seed | difference and interval (atol 1e-9) |
| `quantiles` | values and quantile levels | expected quantiles |

The file is stored minified on purpose: it is data, not something to read or edit by hand.

There is no script that regenerates it, and none should be added: the values are only a check while they come from a different implementation. Producing them from this repository's own functions would make the test compare the code with itself. Changing a case means recording new numbers from an independent implementation and replacing that case.
