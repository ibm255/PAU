# PAU
# Putting the Phase Transition Inside the Network

**Phase–Affective Unit (PAU): a verifiable, phase-transition-based internal affective state for language models.**

This repository contains the code, data-processing scripts, evaluation scripts, and archived experiment outputs for the paper submitted to *Neural Networks*, Special Issue on Neural Networks for Human-Centric Perception, Affect, and Experience.

## What this is

PAU moves a Landau-type affective phase-transition theory from a descriptive model into a network module. Instead of learning an affect vector directly, the model emits three parameters of a quartic potential. Analytic solving turns that potential into a ten-dimensional state, closed-form phase-transition thresholds, and a phase label.

Because the state is *defined* rather than learned, its defining relations can be recomputed and challenged by a third party. We call this property **verifiability**.

## Key results

- **Verifiability delivered.** The construction's relations are written as executable assertions, all passing on the archived checkpoints. Analytic gradients and closed-form thresholds are available without extra fitting.
- **Accuracy not gained.** Under a parameter-matched ablation on ToMESC, the potential head and an identically shaped MLP head show no significant difference in strategy accuracy (0.2375 vs 0.2275, 0.75 SE; majority-class floor 0.1905). 83% of the total gain comes from the supervision itself.
- **Semantic validity not established.** On EmoBank, predicted valence correlates near zero with human annotation (corr = −0.0087). This is a consequence of the label firewall: affective labels never enter training, so the reported coordinates are not claimed to be human emotion.

The negative result is reported as a reading of the current experimental conditions, not a verdict on the construction. See the paper for the three caveats that qualify it.

## Repository layout

```
pau/     model construction, training, and evaluation scripts
Data/    processed ToMESC splits and preprocessing scripts
runs/    archived outputs, metrics, and evaluation JSONs
```

Figures and the manuscript are distributed separately from the code archive.

## Reproducing the checks

The consistency suite recomputes the defining relations from the archived outputs:

```bash
cd pau
python test_pau.py          # full assertion output
```

See `pau/test_log.txt` for the archived run log. Every numeric claim in the paper is mapped to its source file in the manuscript's appendix on number provenance.

## Training configuration

|                  | Qwen2.5-1.5B               | GPT-2 124M       |
| ---------------- | -------------------------- | ---------------- |
| Backbone         | frozen + LoRA (r=16, α=32) | full fine-tuning |
| Epochs           | 3                          | 3                |
| Effective batch  | 8                          | 8                |
| λ_rank / λ_probe | 2.0 / 0.2                  | 2.0 / 0.2        |
| Optimizer        | AdamW, betas (0.9, 0.98)   | same             |
| Seed             | 42                         | 42               |

Full hyperparameters are in the paper's appendix on training settings and in `runs/*/args.json`.

## Data

Experiments use the ToMESC dataset (Kim & Kim, 2025), derived from ESConv under CC BY-NC 4.0, for academic research use only. Semantic validity is evaluated on EmoBank (Buechel & Hahn, 2017).

## Citation

Citation information will be added upon publication.

## License

Code released for academic research use. The datasets retain their original licenses (CC BY-NC 4.0 for ToMESC/ESConv).

