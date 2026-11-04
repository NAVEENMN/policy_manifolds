# Policy Manifolds web demo

Run these commands from the repository root. The website uses the bundled actors
under `website/web_dist/` and selected model metadata under `models/`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r website/requirements-mujoco.txt
python website/app.py
```

Open http://127.0.0.1:7860. For LunarLander, also install SWIG and the Box2D
dependencies in the root `requirements.txt`. The Classic Control browser demos
can be served with just `python3 website/app.py`, without simulator packages.

The nine MuJoCo demos use a 3D viewer: drag to orbit, scroll to zoom, and
Shift-drag to pan. Orbit, Side, Top, camera reset, and Follow controls appear
above the simulation. Rendering does not change the trained policy or physics.
The network and editable curves show the loaded actor; only the selected
environment is loaded initially.

## Download trained model weights

Select an environment, then click **Download model weights** beneath the training
algorithm. All 14 available demos have a ZIP matched to the exact checkpoint
displayed. It contains:

- The unchanged Stable-Baselines3 checkpoint and portable actor JSON.
- Matching frozen normalization, when required.
- A standalone NumPy inference script and environment dependencies.
- Recorded training settings, architecture, algorithm, and file hashes.

Downloads contain the original trained policy. Use **Export edits** separately
to save browser curve changes. After extracting a download, run from its folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# For LunarLander, install SWIG first: python -m pip install swig
python -m pip install -r requirements.txt
python inference.py --episodes 20 --seed 100000 --output evaluation.json
```

Or import `Policy` from `inference.py` and call `Policy('actor.json').predict(obs)`.
The portable actor includes fixed observation preprocessing and needs only NumPy
to predict actions. Loading the original checkpoint directly through SB3 also
requires its original custom policy classes and compatible training packages.

These downloads support inference reproduction. They do not include the complete
training campaign or replay buffers needed for exact training resume. The demo
may display a different checkpoint from the best published result. New evaluation
seeds can produce different scores; validation scores used to select checkpoints
are not independent test results. See the included README for further details.

## Maintain the downloads

Commit and deploy `website/web_dist/downloads/` along with the site. Its ZIPs are
intentionally allowed through `.gitignore`. No external file host or extra server
endpoint is needed. Checkpoints are downloaded only when the visitor clicks.

After promoting another actor, rebuild using the training Python environment and
trusted checkpoint collections (repeat `--checkpoint-root` as needed):

```bash
python website/tools/build_model_downloads.py --checkpoint-root /path/to/training/models --checkpoint-root /path/to/results
node website/tests/test_model_downloads.mjs
python website/tests/check_download_bundles.py
```

The builder verifies checkpoint fingerprints and normalization against the
browser actor exports. The button is disabled when no matching bundle exists;
it never offers a different model as a substitute.
