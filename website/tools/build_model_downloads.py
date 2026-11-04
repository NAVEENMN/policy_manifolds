"""Bundle the exact checkpoints used by the website, with portable inference.

Run with the training virtualenv and trusted checkpoint directories. This reads
VecNormalize snapshots to verify that their statistics match the served actor.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policy_manifolds.paths import ENVIRONMENTS, MODELS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(data):
    return (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()


def normalization_bytes(checkpoints, stats):
    if not stats:
        return None
    import numpy as np
    for checkpoint in checkpoints:
        names = ['normalization.pkl', 'best_normalization.pkl'] if checkpoint.name == 'model.zip' else [checkpoint.stem.replace('_model', '_normalization') + '.pkl', 'normalization.pkl']
        for name in dict.fromkeys(names):
            path = checkpoint.with_name(name)
            if not path.is_file():
                continue
            raw = path.read_bytes()
            with path.open('rb') as stream:
                vec = pickle.load(stream)
            if (np.array_equal(vec.obs_rms.mean, stats['mean']) and np.array_equal(vec.obs_rms.var, stats['var'])
                    and vec.epsilon == stats['epsilon'] and vec.clip_obs == stats['clip']):
                return raw
    raise ValueError('No normalization snapshot matches the actor and checkpoint.')


def requirements(env):
    if env.endswith('-v5'):
        return 'numpy>=1.24,<3\ngymnasium[mujoco]==1.1.1\nmujoco==3.2.7\nimageio==2.37.2\n'
    if env == 'LunarLander-v3':
        return '# Install SWIG first: python -m pip install swig\nnumpy>=1.24,<3\ngymnasium[box2d]==1.1.1\n'
    return 'numpy>=1.24,<3\ngymnasium[classic-control]==1.1.1\n'


def readme(env, checkpoint_sha, norm):
    extra = "python -m pip install swig\n" if env == 'LunarLander-v3' else ''
    return f'''# {env} — trained model weights

This is the original checkpoint paired with the policy displayed on Policy
Manifolds. Browser curve edits are not included; use Export edits on the website
to save those separately.

Checkpoint SHA-256: `{checkpoint_sha}`

## Reproduce inference

Python 3.11 is recommended. From this extracted directory:

```bash
python -m venv .venv
source .venv/bin/activate
{extra}python -m pip install -r requirements.txt
python inference.py --episodes 20 --seed 100000 --output evaluation.json
```

Or use the weights in your own code:

```python
from inference import Policy
policy = Policy('actor.json')
action = policy.predict(observation)
```

`actor.json` contains the exact deterministic policy weights served by the site,
the architecture, action mapping, and all fixed observation preprocessing.
The portable NumPy implementation does not unpickle or require the original
training scripts. MuJoCo or Box2D is needed only to step that environment.
Classic Control browser reset seeds use a different RNG from Gymnasium; equal
seed numbers alone do not guarantee identical browser and Python trajectories.

## Files and training scope

- `checkpoint.zip`: the original full Stable-Baselines3 archive, unchanged.
- `actor.json`: portable inference weights and preprocessing.
- `inference.py`, `requirements.txt`: deterministic inference and evaluation.
- `training_config.json`: recorded checkpoint hyperparameters and versions.
- `manifest.json`: environment, architecture, algorithm, and file hashes.
{'- `normalization.pkl`: the frozen VecNormalize snapshot matched to this checkpoint; the same statistics are embedded in actor.json.' if norm else '- This actor needs no separate running-normalization snapshot.'}

The full SB3 checkpoint retains its original custom policy class references.
Loading it through SB3 requires those classes from the original training code,
plus compatible Torch, InKAN and SB3 versions. Use the portable actor above for
inference without those class-import dependencies. `training_config.json` and
the checkpoint record the available settings; a replay buffer and complete
training campaign are not included, so this is not an exact training-resume or
from-scratch reproduction package. Validation returns selected during training
are not independent test results. New evaluation seeds or simulator versions
may produce different scores.

Project source: https://github.com/NAVEENMN/policy_manifolds
'''


def build(checkpoint_roots):
    by_hash = {}
    for root in checkpoint_roots:
        if not root.is_dir():
            raise ValueError(f'Checkpoint directory does not exist: {root}')
        for path in sorted(root.rglob('*.zip')):
            by_hash.setdefault(sha(path.read_bytes()), []).append(path)
    bundles = []
    catalog = {'format': 'policy-manifolds-model-downloads-v1', 'models': {}}
    for env, spec in ENVIRONMENTS.items():
        actor_path = ROOT / 'web_dist' / spec['file']
        if not actor_path.is_file():
            continue
        actor_bytes = actor_path.read_bytes()
        actor = json.loads(actor_bytes)
        fingerprint = actor.get('checkpoint_sha256', actor.get('sha256'))
        matches = by_hash.get(fingerprint, [])
        if not matches:
            raise ValueError(f'{env}: exact checkpoint {fingerprint} was not found; no substitute will be packaged.')
        checkpoint = matches[0].read_bytes()
        normalization = normalization_bytes(matches, actor.get('observation_normalization', actor.get('observationNormalization')))
        with ZipFile(matches[0]) as archive:
            raw = json.loads(archive.read('data'))
            fields = ['seed', 'num_timesteps', '_n_updates', 'n_envs', 'learning_rate', 'gamma', 'tau',
                      'batch_size', 'buffer_size', 'learning_starts', 'gradient_steps', 'n_steps', 'n_epochs',
                      'ent_coef', 'target_entropy', 'target_update_interval', 'gae_lambda', 'max_grad_norm']
            training = {k: raw[k] for k in fields if k in raw and isinstance(raw[k], (str, int, float, bool, type(None)))}
            training['stable_baselines3_version'] = archive.read('_stable_baselines3_version').decode().strip()
            training['system_info'] = archive.read('system_info.txt').decode() if 'system_info.txt' in archive.namelist() else None
        algorithm = actor.get('demo', {}).get('algorithm', spec['algorithm'])
        contents = {'checkpoint.zip': checkpoint, 'actor.json': actor_bytes,
                    'inference.py': (ROOT / 'download_support/inference.py').read_bytes(),
                    'requirements.txt': requirements(env).encode(), 'training_config.json': json_bytes(training),
                    'README.md': readme(env, fingerprint, normalization is not None).encode()}
        if normalization is not None:
            contents['normalization.pkl'] = normalization
        contents['manifest.json'] = json_bytes({'format': 'policy-manifolds-checkpoint-bundle-v1',
            'environment': env, 'algorithm': algorithm, 'architecture': actor['architecture'],
            'checkpoint_sha256': fingerprint, 'actor_sha256': sha(actor_bytes),
            'selection_record': actor.get('demo'), 'files': {name: sha(data) for name, data in contents.items()}})
        filename = f'{env}-{fingerprint[:12]}.zip'
        bundles.append((filename, contents))
        catalog['models'][env] = {'file': 'downloads/' + filename, 'filename': filename,
            'checkpoint_sha256': fingerprint, 'algorithm': algorithm, 'includes_normalization': normalization is not None}
    # Resolve and validate all fourteen source pairings before writing outputs.
    output = ROOT / 'web_dist/downloads'
    output.mkdir(exist_ok=True)
    for filename, contents in bundles:
        temp = output / (filename + '.tmp')
        with ZipFile(temp, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name, data in sorted(contents.items()):
                info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED; info.external_attr = 0o100644 << 16
                archive.writestr(info, data)
        destination = output / filename
        temp.replace(destination)
        entry = next(v for v in catalog['models'].values() if v['filename'] == filename)
        entry.update(bytes=destination.stat().st_size, bundle_sha256=sha(destination.read_bytes()))
    temp = output / 'manifest.json.tmp'
    temp.write_bytes(json_bytes(catalog));temp.replace(output / 'manifest.json')
    return catalog


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-root', type=Path, action='append', default=[], help='Repeat for trusted checkpoint collections')
    args = parser.parse_args()
    catalog = build([MODELS, *[p.expanduser().resolve() for p in args.checkpoint_root]])
    for env, item in catalog['models'].items():
        print(f"{env}: {item['filename']} ({item['bytes']:,} bytes)")
