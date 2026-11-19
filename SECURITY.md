# Security

`qeval` runs locally. It downloads models and datasets from the Hugging Face Hub, pinned by revision
hash, and writes reports to a directory you choose. It opens no network service and sends no
telemetry.

Model checkpoints can contain executable code. `qeval` loads weights through `transformers` and does
not pass `trust_remote_code`, so a checkpoint that needs it will fail to load rather than run its code.
Only evaluate checkpoints you trust.

To report a vulnerability, use GitHub's private vulnerability reporting on this repository (Security
tab, "Report a vulnerability") rather than a public issue. Expect an answer within a week.
