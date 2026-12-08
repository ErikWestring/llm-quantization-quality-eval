# Per-layer error against the reference

NMSE = ||h_quant - h_ref||^2 / ||h_ref||^2 in dB, lower is better. *Local* feeds the build the reference's own input at every module, so it isolates that module's own error; *propagated* runs the build freely, so errors from earlier layers pile up. A layer's NMSE is the mean of its modules' per-module NMSE, not a block-output NMSE. *Swap KL* is the KL when only that layer comes from the build.

## fp8-dynamic

| layer | mean per-module local NMSE (dB) | mean per-module propagated NMSE (dB) | swap KL |
| --- | --- | --- | --- |
| 0 | -30.1 | -30.1 | 1.240e-03 |
| 1 | -29.2 | -27.3 | 1.697e-03 |
| 2 | -31.8 | -28.1 | 1.378e-03 |
| 3 | -27.6 | -24.5 | 2.434e-03 |
| 4 | -28.3 | -23.0 | 1.509e-03 |
| 5 | -28.5 | -22.7 | 8.923e-04 |
| 6 | -28.8 | -22.6 | 9.326e-04 |
| 7 | -24.6 | -20.3 | 1.104e-03 |
| 8 | -28.3 | -20.3 | 6.257e-04 |
| 9 | -28.2 | -20.1 | 6.537e-04 |
| 10 | -28.2 | -20.2 | 6.515e-04 |
| 11 | -23.7 | -18.3 | 9.209e-04 |
| 12 | -28.1 | -18.6 | 5.976e-04 |
| 13 | -28.1 | -18.8 | 5.809e-04 |
| 14 | -28.1 | -19.3 | 5.670e-04 |
| 15 | -23.6 | -17.5 | 7.019e-04 |
| 16 | -28.1 | -18.6 | 5.580e-04 |
| 17 | -28.0 | -19.0 | 5.552e-04 |
| 18 | -28.8 | -20.9 | 5.687e-04 |
| 19 | -25.1 | -19.3 | 6.779e-04 |
| 20 | -28.5 | -20.6 | 5.225e-04 |
| 21 | -28.5 | -21.1 | 5.263e-04 |
| 22 | -29.4 | -21.4 | 5.393e-04 |
| 23 | -25.2 | -19.5 | 5.619e-04 |
| 24 | -28.5 | -21.3 | 4.924e-04 |
| 25 | -28.5 | -21.5 | 4.772e-04 |
| 26 | -29.6 | -21.2 | 4.767e-04 |
| 27 | -25.9 | -20.1 | 5.577e-04 |
| 28 | -28.7 | -21.1 | 4.522e-04 |
| 29 | -29.3 | -21.3 | 4.449e-04 |
| 30 | -29.7 | -20.3 | 4.511e-04 |
| 31 | -28.5 | -22.5 | 7.635e-04 |

### Worst 10 modules

| module | local rel L2 | local NMSE (dB) | propagated rel L2 | propagated NMSE (dB) |
| --- | --- | --- | --- | --- |
| model.language_model.layers.15.self_attn | 0.0746 | -22.5 | 0.1305 | -17.7 |
| model.language_model.layers.11.self_attn | 0.0739 | -22.6 | 0.1163 | -18.7 |
| model.language_model.layers.7.self_attn | 0.0644 | -23.8 | 0.0901 | -20.9 |
| model.language_model.layers.19.self_attn | 0.0588 | -24.6 | 0.1070 | -19.4 |
| model.language_model.layers.23.self_attn | 0.0581 | -24.7 | 0.1117 | -19.0 |
| model.language_model.layers.17.mlp | 0.0563 | -25.0 | 0.1193 | -18.5 |
| model.language_model.layers.15.mlp | 0.0560 | -25.0 | 0.1347 | -17.4 |
| model.language_model.layers.12.mlp | 0.0559 | -25.0 | 0.1270 | -17.9 |
| model.language_model.layers.13.mlp | 0.0558 | -25.1 | 0.1266 | -18.0 |
| model.language_model.layers.11.mlp | 0.0558 | -25.1 | 0.1273 | -17.9 |

### Worst 10 Linears

| module | local rel L2 | local NMSE (dB) |
| --- | --- | --- |
| model.language_model.layers.11.self_attn.o_proj | 0.0576 | -24.8 |
| model.language_model.layers.15.self_attn.o_proj | 0.0575 | -24.8 |
| model.language_model.layers.7.self_attn.o_proj | 0.0491 | -26.2 |
| model.language_model.layers.19.self_attn.o_proj | 0.0429 | -27.4 |
| model.language_model.layers.23.self_attn.o_proj | 0.0421 | -27.5 |
| model.language_model.layers.25.mlp.down_proj | 0.0366 | -28.7 |
| model.language_model.layers.2.mlp.up_proj | 0.0364 | -28.8 |
| model.language_model.layers.17.mlp.down_proj | 0.0364 | -28.8 |
| model.language_model.layers.24.mlp.down_proj | 0.0363 | -28.8 |
| model.language_model.layers.21.mlp.down_proj | 0.0362 | -28.8 |

## gptq-w4a16

| layer | mean per-module local NMSE (dB) | mean per-module propagated NMSE (dB) | swap KL |
| --- | --- | --- | --- |
| 0 | -20.1 | -20.1 | 6.001e-03 |
| 1 | -18.8 | -17.3 | 9.202e-03 |
| 2 | -21.6 | -18.2 | 6.423e-03 |
| 3 | -17.6 | -14.7 | 1.228e-02 |
| 4 | -17.9 | -13.0 | 8.273e-03 |
| 5 | -18.3 | -12.8 | 5.853e-03 |
| 6 | -18.2 | -12.6 | 4.080e-03 |
| 7 | -15.2 | -10.7 | 7.255e-03 |
| 8 | -18.0 | -10.6 | 2.480e-03 |
| 9 | -17.8 | -10.4 | 2.587e-03 |
| 10 | -17.9 | -10.5 | 2.397e-03 |
| 11 | -14.7 | -9.1 | 3.112e-03 |
| 12 | -17.9 | -9.3 | 2.031e-03 |
| 13 | -18.2 | -9.6 | 1.674e-03 |
| 14 | -18.4 | -10.2 | 1.787e-03 |
| 15 | -15.1 | -9.0 | 2.707e-03 |
| 16 | -18.6 | -9.8 | 1.458e-03 |
| 17 | -18.3 | -10.1 | 1.471e-03 |
| 18 | -19.1 | -11.8 | 1.904e-03 |
| 19 | -15.7 | -10.5 | 3.108e-03 |
| 20 | -18.4 | -11.6 | 1.798e-03 |
| 21 | -18.3 | -12.0 | 1.905e-03 |
| 22 | -19.3 | -12.3 | 2.232e-03 |
| 23 | -15.3 | -10.5 | 2.957e-03 |
| 24 | -18.1 | -12.2 | 2.185e-03 |
| 25 | -18.2 | -12.4 | 2.365e-03 |
| 26 | -19.6 | -12.0 | 2.368e-03 |
| 27 | -16.1 | -10.9 | 3.200e-03 |
| 28 | -18.6 | -12.2 | 2.299e-03 |
| 29 | -19.4 | -12.4 | 2.056e-03 |
| 30 | -20.0 | -12.0 | 1.916e-03 |
| 31 | -19.3 | -13.9 | 5.098e-03 |

### Worst 10 modules

| module | local rel L2 | local NMSE (dB) | propagated rel L2 | propagated NMSE (dB) |
| --- | --- | --- | --- | --- |
| model.language_model.layers.11.self_attn | 0.1871 | -14.6 | 0.3216 | -9.9 |
| model.language_model.layers.9.mlp | 0.1820 | -14.8 | 0.3415 | -9.3 |
| model.language_model.layers.10.mlp | 0.1809 | -14.9 | 0.3365 | -9.5 |
| model.language_model.layers.4.mlp | 0.1806 | -14.9 | 0.2719 | -11.3 |
| model.language_model.layers.12.mlp | 0.1801 | -14.9 | 0.3734 | -8.6 |
| model.language_model.layers.15.self_attn | 0.1796 | -14.9 | 0.3367 | -9.5 |
| model.language_model.layers.11.mlp | 0.1789 | -15.0 | 0.3758 | -8.5 |
| model.language_model.layers.7.self_attn | 0.1780 | -15.0 | 0.2629 | -11.6 |
| model.language_model.layers.8.mlp | 0.1773 | -15.0 | 0.3293 | -9.6 |
| model.language_model.layers.24.mlp | 0.1751 | -15.1 | 0.2869 | -10.8 |

### Worst 10 Linears

| module | local rel L2 | local NMSE (dB) |
| --- | --- | --- |
| model.language_model.layers.24.mlp.down_proj | 0.1266 | -17.9 |
| model.language_model.layers.25.mlp.down_proj | 0.1249 | -18.1 |
| model.language_model.layers.21.mlp.down_proj | 0.1248 | -18.1 |
| model.language_model.layers.20.mlp.down_proj | 0.1237 | -18.2 |
| model.language_model.layers.23.mlp.down_proj | 0.1218 | -18.3 |
| model.language_model.layers.9.mlp.down_proj | 0.1216 | -18.3 |
| model.language_model.layers.8.mlp.up_proj | 0.1214 | -18.3 |
| model.language_model.layers.9.mlp.up_proj | 0.1212 | -18.3 |
| model.language_model.layers.4.mlp.down_proj | 0.1208 | -18.4 |
| model.language_model.layers.7.mlp.up_proj | 0.1204 | -18.4 |

## autoround-int4

| layer | mean per-module local NMSE (dB) | mean per-module propagated NMSE (dB) | swap KL |
| --- | --- | --- | --- |
| 0 | -19.5 | -17.5 | 1.028e-02 |
| 1 | -18.1 | -15.9 | 9.687e-03 |
| 2 | -19.2 | -16.5 | 9.576e-03 |
| 3 | -19.2 | -15.6 | 7.622e-03 |
| 4 | -17.2 | -13.3 | 7.897e-03 |
| 5 | -17.1 | -12.9 | 7.148e-03 |
| 6 | -16.7 | -12.5 | 7.674e-03 |
| 7 | -16.8 | -11.9 | 6.078e-03 |
| 8 | -16.5 | -11.2 | 3.791e-03 |
| 9 | -16.4 | -11.0 | 2.589e-03 |
| 10 | -16.5 | -11.0 | 3.565e-03 |
| 11 | -16.1 | -10.4 | 2.401e-03 |
| 12 | -16.0 | -10.1 | 1.879e-03 |
| 13 | -16.3 | -10.3 | 1.738e-03 |
| 14 | -16.6 | -10.7 | 2.015e-03 |
| 15 | -15.8 | -10.1 | 2.052e-03 |
| 16 | -16.4 | -10.5 | 1.735e-03 |
| 17 | -16.2 | -10.6 | 1.902e-03 |
| 18 | -16.8 | -12.2 | 2.320e-03 |
| 19 | -16.4 | -11.6 | 2.565e-03 |
| 20 | -16.7 | -12.1 | 1.733e-03 |
| 21 | -16.9 | -12.7 | 1.741e-03 |
| 22 | -17.0 | -12.8 | 2.064e-03 |
| 23 | -16.4 | -11.8 | 2.013e-03 |
| 24 | -17.3 | -12.9 | 2.122e-03 |
| 25 | -17.1 | -13.0 | 1.847e-03 |
| 26 | -17.2 | -12.5 | 2.130e-03 |
| 27 | -16.4 | -12.0 | 2.262e-03 |
| 28 | -17.5 | -13.0 | 1.961e-03 |
| 29 | -17.3 | -12.9 | 1.732e-03 |
| 30 | -17.4 | -12.7 | 1.961e-03 |
| 31 | -17.9 | -14.6 | 4.185e-03 |

### Worst 10 modules

| module | local rel L2 | local NMSE (dB) | propagated rel L2 | propagated NMSE (dB) |
| --- | --- | --- | --- | --- |
| model.language_model.layers.15.self_attn | 0.1769 | -15.0 | 0.3023 | -10.4 |
| model.language_model.layers.12.linear_attn | 0.1733 | -15.2 | 0.3079 | -10.2 |
| model.language_model.layers.11.self_attn | 0.1715 | -15.3 | 0.2846 | -10.9 |
| model.language_model.layers.17.linear_attn | 0.1637 | -15.7 | 0.2937 | -10.6 |
| model.language_model.layers.31.self_attn | 0.1622 | -15.8 | 0.2236 | -13.0 |
| model.language_model.layers.23.self_attn | 0.1619 | -15.8 | 0.2705 | -11.4 |
| model.language_model.layers.9.linear_attn | 0.1619 | -15.8 | 0.2712 | -11.3 |
| model.language_model.layers.16.linear_attn | 0.1615 | -15.8 | 0.2899 | -10.8 |
| model.language_model.layers.19.self_attn | 0.1611 | -15.9 | 0.2597 | -11.7 |
| model.language_model.layers.8.linear_attn | 0.1610 | -15.9 | 0.2685 | -11.4 |

### Worst 10 Linears

| module | local rel L2 | local NMSE (dB) |
| --- | --- | --- |
| model.language_model.layers.31.self_attn.o_proj | 0.1394 | -17.1 |
| model.language_model.layers.15.self_attn.o_proj | 0.1383 | -17.2 |
| model.language_model.layers.11.self_attn.o_proj | 0.1364 | -17.3 |
| model.language_model.layers.7.self_attn.o_proj | 0.1259 | -18.0 |
| model.language_model.layers.23.self_attn.o_proj | 0.1244 | -18.1 |
| model.language_model.layers.12.linear_attn.out_proj | 0.1225 | -18.2 |
| model.language_model.layers.19.self_attn.o_proj | 0.1184 | -18.5 |
| model.language_model.layers.16.linear_attn.out_proj | 0.1177 | -18.6 |
| model.language_model.layers.27.self_attn.o_proj | 0.1167 | -18.7 |
| model.language_model.layers.30.linear_attn.out_proj | 0.1166 | -18.7 |
