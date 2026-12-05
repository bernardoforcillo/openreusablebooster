# Space: simulatore booster

Monorepo Rust per il simulatore di volo di un booster.

- `crates/msgs`: tipi di messaggio condivisi (`no_std`, nessuna dipendenza).
- `crates/sim-models`: modelli fisici e dei componenti.
- `crates/sim-core`: motore di simulazione.
- `crates/sim-runner`: eseguibile che lancia le simulazioni.
- `vehicles/`: definizioni dei veicoli.
- `scenarios/`: scenari di simulazione.

## Come verificare

Dalla radice del repository, in Git Bash:

```bash
bash scripts/check.sh
```

Lo script esegue in ordine: formattazione, clippy, test e build di `msgs` per `aarch64-unknown-none`, fermandosi al primo errore.
