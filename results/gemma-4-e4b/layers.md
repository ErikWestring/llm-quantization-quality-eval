# Per-layer error against the reference

NMSE = ||h_quant - h_ref||^2 / ||h_ref||^2 in dB, lower is better. *Local* feeds the build the reference's own input at every module, so it isolates that module's own error; *propagated* runs the build freely, so errors from earlier layers pile up. A layer's NMSE is the mean of its modules' per-module NMSE, not a block-output NMSE. *Swap KL* is the KL when only that layer comes from the build.

## unsloth-bnb-4bit

| layer | mean per-module local NMSE (dB) | mean per-module propagated NMSE (dB) | swap KL |
| --- | --- | --- | --- |
| 0 | -23.1 | -22.8 | 3.787e-02 |
| 1 | -29.9 | -24.9 | 5.007e-02 |
| 2 | -23.8 | -21.8 | 3.950e-02 |
| 3 | -22.3 | -20.4 | 4.758e-02 |
| 4 | -23.5 | -21.1 | 4.433e-02 |
| 5 | -22.7 | -20.2 | 6.306e-02 |
| 6 | -25.0 | -21.9 | 3.169e-02 |
| 7 | -23.3 | -20.2 | 2.684e-02 |
| 8 | -23.1 | -20.0 | 3.441e-02 |
| 9 | -24.5 | -20.6 | 4.761e-02 |
| 10 | -21.9 | -19.3 | 7.260e-02 |
| 11 | -20.1 | -16.0 | 8.684e-02 |
| 12 | -22.7 | -17.9 | 3.401e-02 |
| 13 | -21.2 | -16.4 | 2.304e-02 |
| 14 | -21.8 | -15.6 | 2.377e-02 |
| 15 | -21.3 | -13.5 | 3.008e-02 |
| 16 | -18.7 | -12.4 | 5.369e-02 |
| 17 | -15.6 | -9.2 | 8.865e-02 |
| 18 | -17.8 | -9.9 | 2.682e-02 |
| 19 | -18.6 | -10.1 | 2.357e-02 |
| 20 | -200.0 | -11.2 | 0.000e+00 |
| 21 | -19.3 | -10.8 | 2.760e-02 |
| 22 | -200.0 | -13.6 | 0.000e+00 |
| 23 | -23.3 | -11.8 | 9.563e-03 |
| 24 | -23.3 | -13.6 | 4.812e-03 |
| 25 | -22.7 | -13.6 | 3.011e-03 |
| 26 | -22.1 | -12.9 | 3.219e-03 |
| 27 | -22.0 | -13.6 | 5.463e-03 |
| 28 | -22.7 | -13.6 | 1.096e-02 |
| 29 | -19.2 | -10.0 | 1.976e-02 |
| 30 | -23.0 | -12.8 | 4.277e-03 |
| 31 | -23.7 | -13.4 | 2.316e-03 |
| 32 | -22.6 | -12.6 | 2.001e-03 |
| 33 | -23.7 | -12.5 | 2.746e-03 |
| 34 | -23.4 | -13.7 | 2.226e-03 |
| 35 | -19.1 | -10.4 | 6.768e-03 |
| 36 | -24.2 | -13.4 | 1.997e-03 |
| 37 | -24.9 | -13.2 | 1.203e-03 |
| 38 | -25.0 | -14.9 | 1.094e-03 |
| 39 | -26.0 | -15.1 | 1.380e-03 |
| 40 | -24.9 | -14.8 | 3.908e-03 |
| 41 | -200.0 | -10.7 | 0.000e+00 |

### Worst 10 modules

| module | local rel L2 | local NMSE (dB) | propagated rel L2 | propagated NMSE (dB) |
| --- | --- | --- | --- | --- |
| model.language_model.layers.17.self_attn | 0.2192 | -13.2 | 0.4013 | -7.9 |
| model.language_model.layers.18.self_attn | 0.1608 | -15.9 | 0.3432 | -9.3 |
| model.language_model.layers.21.self_attn | 0.1541 | -16.2 | 0.3438 | -9.3 |
| model.language_model.layers.35.self_attn | 0.1450 | -16.8 | 0.3863 | -8.3 |
| model.language_model.layers.19.self_attn | 0.1444 | -16.8 | 0.3344 | -9.5 |
| model.language_model.layers.16.self_attn | 0.1420 | -17.0 | 0.2354 | -12.6 |
| model.language_model.layers.29.self_attn | 0.1294 | -17.8 | 0.3595 | -8.9 |
| model.language_model.layers.11.self_attn | 0.1177 | -18.6 | 0.1690 | -15.4 |
| model.language_model.layers.13.self_attn | 0.1049 | -19.6 | 0.1657 | -15.6 |
| model.language_model.layers.15.self_attn | 0.0979 | -20.2 | 0.1623 | -15.8 |

### Worst 10 Linears

| module | local rel L2 | local NMSE (dB) |
| --- | --- | --- |
| model.language_model.layers.17.self_attn.o_proj | 0.1616 | -15.8 |
| model.language_model.layers.35.self_attn.o_proj | 0.1206 | -18.4 |
| model.language_model.layers.29.self_attn.o_proj | 0.1182 | -18.5 |
| model.language_model.layers.40.self_attn.q_proj | 0.1109 | -19.1 |
| model.language_model.layers.17.self_attn.v_proj | 0.1077 | -19.4 |
| model.language_model.layers.21.self_attn.v_proj | 0.1072 | -19.4 |
| model.language_model.layers.21.self_attn.o_proj | 0.1051 | -19.6 |
| model.language_model.layers.35.self_attn.q_proj | 0.1034 | -19.7 |
| model.language_model.layers.18.self_attn.v_proj | 0.1030 | -19.7 |
| model.language_model.layers.19.self_attn.o_proj | 0.1022 | -19.8 |
