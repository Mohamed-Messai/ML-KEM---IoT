# mlkem-iot-toolkit

Reproducible code for the article *When Is ML-KEM Feasible on Constrained IoT Networks? A Multi-Protocol Energy, Latency, and Reliability Analysis*.

It reproduces every result and figure of the article from one program:

| Part | Content |
|------|---------|
| A | From-scratch ML-KEM-512 (FIPS 203), checked bit for bit against the reference |
| B | BLE energy model rebuilt from Liu et al. (SenSys 2026) |
| C | Adaptive level selector (nominal version) |
| D | Handshake reliability per protocol |
| E | Benchmark of the primitives (liboqs, optional) |
| F | Figures (matplotlib, optional) |
| G | Retry-aware model and selector v2 |
| H | Time breakdown for Wi-Fi, Zigbee and LoRaWAN |
| I | Hybrid ML-KEM + AEAD protocol |
| J | Key life cycle (refresh and revocation) |
| K | NB-IoT and Sigfox, six-protocol comparison, critical thresholds |
| L | Constrained adaptive scheme (energy, network, security) and comparison with fixed ML-KEM-512/768/1024 over 450 scenarios |

## Usage

```bash
python mlkem_iot_toolkit.py
```

Results are written to `resultats/*.csv` and figures to `figures/*.png`.
The code uses the Python standard library only; `liboqs-python` (Part E) and `matplotlib` (Part F) are optional.
The `fr/` folder holds the same program with French comments and console output.

## Notes

- Results come from an analytical model fitted on published measurements, not from new hardware experiments.
- Any parameter that does not come from a cited source is stated as a hypothesis in the code.

## License

MIT, see `LICENSE`.
