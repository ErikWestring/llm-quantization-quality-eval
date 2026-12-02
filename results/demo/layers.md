# Per-layer error against the reference

NMSE = ||h_quant - h_ref||^2 / ||h_ref||^2 in dB, lower is better. *Local* feeds the build the reference's own input at every module, so it isolates that module's own error; *propagated* runs the build freely, so errors from earlier layers pile up. A layer's NMSE is the mean of its modules' per-module NMSE, not a block-output NMSE. *Swap KL* is the KL when only that layer comes from the build.

## rtn-int4

| layer | mean per-module local NMSE (dB) | mean per-module propagated NMSE (dB) | swap KL |
| --- | --- | --- | --- |
| 0 | -14.3 | -10.8 | 3.675e-02 |
| 1 | -14.5 | -8.8 | 8.329e-03 |
| 2 | -14.1 | -8.4 | 8.364e-03 |
| 3 | -13.0 | -6.7 | 7.838e-03 |
| 4 | -13.3 | -6.0 | 5.119e-03 |
| 5 | -13.1 | -6.1 | 4.678e-03 |
| 6 | -13.6 | -7.4 | 1.268e-02 |
| 7 | -12.3 | -6.1 | 6.114e-03 |
| 8 | -12.5 | -4.9 | 2.614e-03 |
| 9 | -12.3 | -5.1 | 2.789e-03 |
| 10 | -12.8 | -5.6 | 3.128e-03 |
| 11 | -11.5 | -5.8 | 4.200e-03 |
| 12 | -12.3 | -6.0 | 2.790e-03 |
| 13 | -12.8 | -6.6 | 3.317e-03 |
| 14 | -13.3 | -8.1 | 1.465e-02 |
| 15 | -13.3 | -8.5 | 2.160e-02 |
| 16 | -13.3 | -8.0 | 7.889e-03 |
| 17 | -13.6 | -8.1 | 5.985e-03 |
| 18 | -14.3 | -8.9 | 7.403e-03 |
| 19 | -11.2 | -7.1 | 1.289e-02 |
| 20 | -14.5 | -8.7 | 9.338e-03 |
| 21 | -14.0 | -8.1 | 9.095e-03 |
| 22 | -13.4 | -8.3 | 8.595e-03 |
| 23 | -13.5 | -10.0 | 3.865e-02 |

### Worst 10 modules

| module | local rel L2 | local NMSE (dB) | propagated rel L2 | propagated NMSE (dB) |
| --- | --- | --- | --- | --- |
| model.language_model.layers.19.self_attn | 0.3362 | -9.5 | 0.4928 | -6.1 |
| model.language_model.layers.11.self_attn | 0.3077 | -10.2 | 0.4826 | -6.3 |
| model.language_model.layers.7.self_attn | 0.2770 | -11.2 | 0.4190 | -7.6 |
| model.language_model.layers.23.self_attn | 0.2762 | -11.2 | 0.3798 | -8.4 |
| model.language_model.layers.9.linear_attn | 0.2668 | -11.5 | 0.5422 | -5.3 |
| model.language_model.layers.8.linear_attn | 0.2606 | -11.7 | 0.5525 | -5.2 |
| model.language_model.layers.3.self_attn | 0.2578 | -11.8 | 0.4330 | -7.3 |
| model.language_model.layers.12.linear_attn | 0.2493 | -12.1 | 0.4758 | -6.5 |
| model.language_model.layers.10.linear_attn | 0.2487 | -12.1 | 0.5199 | -5.7 |
| model.language_model.layers.5.linear_attn | 0.2443 | -12.2 | 0.4752 | -6.5 |

### Worst 10 Linears

| module | local rel L2 | local NMSE (dB) |
| --- | --- | --- |
| model.language_model.layers.19.self_attn.o_proj | 0.2920 | -10.7 |
| model.language_model.layers.11.self_attn.o_proj | 0.2464 | -12.2 |
| model.language_model.layers.23.self_attn.o_proj | 0.2309 | -12.7 |
| model.language_model.layers.7.self_attn.o_proj | 0.2195 | -13.2 |
| model.language_model.layers.3.self_attn.o_proj | 0.2090 | -13.6 |
| model.language_model.layers.16.linear_attn.out_proj | 0.1951 | -14.2 |
| model.language_model.layers.15.self_attn.o_proj | 0.1920 | -14.3 |
| model.language_model.layers.22.linear_attn.out_proj | 0.1862 | -14.6 |
| model.language_model.layers.8.linear_attn.out_proj | 0.1830 | -14.8 |
| model.language_model.layers.12.linear_attn.out_proj | 0.1820 | -14.8 |
