# Last-Second Sniper

Sparring opponent for local tests (not for competition). Python 3.10+, standard library only.

Silent until the last 0.3 s of a round, then one bid of 1.5x the high bid + 1000 (cap 60% of cash). Price 36, orders ~30% of the shelf.

```bash
python3 bot.py --server http://localhost:8080 --api-key KEY
```

Run one process per team key.
