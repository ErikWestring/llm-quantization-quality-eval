# Per-layer error against the reference

NMSE = ||h_quant - h_ref||^2 / ||h_ref||^2 in dB, lower is better. *Local* feeds the build the reference's own input at every module, so it isolates that module's own error; *propagated* runs the build freely, so errors from earlier layers pile up. A layer's NMSE is the mean of its modules' per-module NMSE, not a block-output NMSE. *Swap KL* is the KL when only that layer comes from the build.

## rtn-int4

| layer | mean per-module local NMSE (dB) | mean per-module propagated NMSE (dB) | swap KL |
| --- | --- | --- | --- |
| 0 | -14.3 | -10.8 | 3.605e-02 |
| 1 | -14.5 | -8.8 | 8.150e-03 |
| 2 | -14.1 | -8.4 | 8.381e-03 |
| 3 | -13.0 | -6.7 | 7.745e-03 |
| 4 | -13.3 | -6.0 | 5.013e-03 |
| 5 | -13.1 | -6.1 | 4.628e-03 |
| 6 | -13.6 | -7.5 | 1.277e-02 |
| 7 | -12.3 | -6.2 | 6.093e-03 |
| 8 | -12.6 | -5.0 | 2.667e-03 |
| 9 | -12.4 | -5.1 | 2.817e-03 |
| 10 | -12.8 | -5.6 | 3.078e-03 |
| 11 | -11.5 | -5.8 | 4.292e-03 |
| 12 | -12.3 | -6.0 | 2.808e-03 |
| 13 | -12.8 | -6.6 | 3.289e-03 |
| 14 | -13.3 | -8.1 | 1.467e-02 |
| 15 | -13.3 | -8.5 | 2.165e-02 |
| 16 | -13.3 | -8.0 | 7.844e-03 |
| 17 | -13.6 | -8.1 | 5.958e-03 |
| 18 | -14.3 | -8.9 | 7.491e-03 |
| 19 | -11.2 | -7.1 | 1.285e-02 |
| 20 | -14.5 | -8.7 | 9.384e-03 |
| 21 | -14.0 | -8.2 | 9.082e-03 |
| 22 | -13.5 | -8.4 | 8.572e-03 |
| 23 | -13.5 | -10.0 | 3.969e-02 |

### Worst 10 modules

| module | local rel L2 | local NMSE (dB) | propagated rel L2 | propagated NMSE (dB) |
| --- | --- | --- | --- | --- |
| model.language_model.layers.19.self_attn | 0.3364 | -9.5 | 0.4915 | -6.2 |
| model.language_model.layers.11.self_attn | 0.3080 | -10.2 | 0.4833 | -6.3 |
| model.language_model.layers.7.self_attn | 0.2763 | -11.2 | 0.4185 | -7.6 |
| model.language_model.layers.23.self_attn | 0.2759 | -11.2 | 0.3791 | -8.4 |
| model.language_model.layers.9.linear_attn | 0.2659 | -11.5 | 0.5409 | -5.3 |
| model.language_model.layers.8.linear_attn | 0.2598 | -11.7 | 0.5509 | -5.2 |
| model.language_model.layers.3.self_attn | 0.2578 | -11.8 | 0.4342 | -7.2 |
| model.language_model.layers.10.linear_attn | 0.2491 | -12.1 | 0.5192 | -5.7 |
| model.language_model.layers.12.linear_attn | 0.2490 | -12.1 | 0.4753 | -6.5 |
| model.language_model.layers.5.linear_attn | 0.2444 | -12.2 | 0.4748 | -6.5 |

### Worst 10 Linears

| module | local rel L2 | local NMSE (dB) |
| --- | --- | --- |
| model.language_model.layers.19.self_attn.o_proj | 0.2918 | -10.7 |
| model.language_model.layers.11.self_attn.o_proj | 0.2466 | -12.2 |
| model.language_model.layers.23.self_attn.o_proj | 0.2311 | -12.7 |
| model.language_model.layers.7.self_attn.o_proj | 0.2193 | -13.2 |
| model.language_model.layers.3.self_attn.o_proj | 0.2090 | -13.6 |
| model.language_model.layers.16.linear_attn.out_proj | 0.1952 | -14.2 |
| model.language_model.layers.15.self_attn.o_proj | 0.1922 | -14.3 |
| model.language_model.layers.22.linear_attn.out_proj | 0.1862 | -14.6 |
| model.language_model.layers.8.linear_attn.out_proj | 0.1830 | -14.7 |
| model.language_model.layers.12.linear_attn.out_proj | 0.1820 | -14.8 |
