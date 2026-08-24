# results/

Local measurements written by `scripts/spikes/`. Gitignored: they describe one machine on one
day, not the project.

Kept rather than deleted because a distributed run reproduces a reference curve, and
`--compare` needs that file to exist:

    python scripts/spikes/spike6_distributed_lora.py --role solo
    python scripts/spikes/spike6_distributed_lora.py --role a --peer <host> \
        --compare results/spike6-result-solo.json

Safe to delete; the next run regenerates whatever it needs.
