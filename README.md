# PPO on CarRacing-v3 (Gymnasium)

This project trains a PPO agent on Gymnasium CarRacing-v3 using Stable-Baselines3.

Main ideas:
- Grayscale observation preprocessing
- 4-frame stacking
- SB3 default NatureCNN (CnnPolicy)
- Hyperparameter tuning across several training runs

The goal was to study training stability and performance improvements through PPO hyperparameter changes.

---

## Project structure

src/
- envs.py            (Environment creation)
- env_wrappers.py    (Observation preprocessing)
- train.py           (Training script)
- play.py            (Visual test of a trained model)

configs/
- 1.json
- 2.json
- 3.json
- 4.json (best configuration)

runs/
- Training outputs (ignored by git)

---

## Installation

Create a virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training

Train using the default (best) configuration:

```bash
python -m src.train
```

Train using another configuration:

```bash
python -m src.train --config configs/2.json
```

Optional:

```bash
--total-timesteps <value>
```

Example:

```bash
python -m src.train --config configs/3.json --total-timesteps 8000000
```

Training outputs are saved in:

runs/<run_name>/

including:
- best_model/best_model.zip
- checkpoints/latest.zip
- TensorBoard logs

---

## Visual test (play)

Run a trained model with rendering:

```bash
python -m src.play --model runs/<run_name>/best_model/best_model.zip
```

Optional arguments:
- --seed
- --max-steps
- --sleep

---

## Configurations

By default, src/train.py uses configs/4.json.

- **Config 1** — PPO baseline  
- **Config 2** — Added target_kl for stability  
- **Config 3** — Reduced clip range and epochs  
- **Config 4** — Best configuration (final model)


Main improvements compared to the baseline:
- adding target_kl
- reducing PPO update aggressiveness
- linear learning rate schedule

---

## Notes

- Training is computationally expensive (millions of timesteps).
- Models and logs are not committed to git (.gitignore).
- The trained model (`best_model.zip`) is available in the GitHub Releases.


---

## Demo video

YouTube demo: https://youtu.be/Wok9I0DoLjQ
