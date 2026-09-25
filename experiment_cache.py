"""
experiment_cache.py
===================
Save and load experiment results so notebooks never repeat long computations.

Handles
-------
- Per-t MP ratio scores  (partial load — loads existing t values, flags missing ones)
- Layerwise MP results
- Ensemble models (state dicts)
- Timing logs  (JSON, rendered as a pretty table on load)

Directory layout
----------------
outputs/Magnitude_Potential/experiments/
  <dataset_key>/
    <model_key>/
      mp_scores/
        t0.01_mode_global_ratio.pt
        t0.1_mode_global_ratio.pt
        ...
      layerwise/
        t1.0_mode_global_ratio.pt
      ensemble_logits.pt
      timing_log.json

Usage (typical notebook pattern)
---------------------------------
    cache = ExperimentCache(
        dataset      = 'cifar10',
        classes      = CLASSES,
        n_per_class  = N_PER_CLASS,
        model_name   = 'MLPCifar10Classifier',
        k            = K,
        epochs       = 30,
        lr           = 1e-3,
        mode         = MODE,
    )

    # ── training ────────────────────────────────────────────────────────────
    model, train_time = cache.load_or_train_model(
        model_cls, model_kwargs, X_train, y_train, device=DEVICE)

    # ── MP scores for multiple t ─────────────────────────────────────────────
    mp_scores_per_t, missing_t = cache.load_mp_scores(T_values)
    for t_val in missing_t:
        t0 = time.perf_counter()
        r  = ...  # compute ratio scores
        elapsed = time.perf_counter() - t0
        cache.save_mp_scores(t_val, r, elapsed, device=DEVICE)
        mp_scores_per_t[t_val] = r

    # ── timing table ─────────────────────────────────────────────────────────
    cache.print_timing_table()
"""

import json
import platform
import socket
import time
from pathlib import Path

import numpy as np
import torch

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from paths import MAGNITUDE_POTENTIAL_DATA_DIR
from prepare_datsets import DEVICE as _DEFAULT_DEVICE
from train import train as _train

# ── helpers ────────────────────────────────────────────────────────────────────

_EXPERIMENTS_DIR = MAGNITUDE_POTENTIAL_DATA_DIR / 'experiments'


def _device_info(device):
    """Return a dict with device type and, for CUDA, GPU name."""
    dev = torch.device(device) if isinstance(device, str) else device
    info = {
        'type': dev.type,
        'hostname': socket.gethostname(),
        'platform': platform.platform(),
    }
    if dev.type == 'cuda':
        idx = dev.index if dev.index is not None else 0
        info['gpu_name'] = torch.cuda.get_device_name(idx)
        info['gpu_memory_gb'] = round(
            torch.cuda.get_device_properties(idx).total_memory / 1e9, 2)
    elif dev.type == 'mps':
        info['chip'] = platform.processor()
    return info


def _t_key(t_val, mode):
    return f't{t_val}_mode_{mode}'


def _fmt_seconds(s):
    if s < 60:
        return f'{s:.1f}s'
    m, sec = divmod(s, 60)
    return f'{int(m)}m{sec:.0f}s'


# ── main class ─────────────────────────────────────────────────────────────────

class ExperimentCache:
    """
    Persistent cache for one experiment configuration.

    Parameters
    ----------
    dataset              : str        — e.g. 'mnist', 'cifar10', 'toy_gaussian'
    classes              : list       — class subset used, e.g. [0, 1, 2]
    n_per_class          : int        — samples per class
    model_name           : str        — architecture name, e.g. 'MLPMNISTClassifier'
    k                    : int        — number of classes in the model head
    epochs               : int        — training epochs
    lr                   : float      — learning rate
    mode                 : str        — MP ratio mode, e.g. 'global_ratio'
    subdir               : str or None — optional extra subdirectory suffix
    extra_dataset_params : dict or None — additional dataset params encoded in the
                           directory name and timing log
    """

    def __init__(self, dataset, classes, n_per_class, model_name, k,
                 epochs, lr, mode='global_ratio', subdir=None,
                 extra_dataset_params=None,
                 train_ratio=0.7):
        classes_str = '-'.join(map(str, sorted(classes)))
        dataset_key = f'{dataset}_classes{classes_str}_npc{n_per_class}'
        if extra_dataset_params:
            for pname, pval in extra_dataset_params.items():
                dataset_key += f'_{pname}{pval}'
        if subdir:
            dataset_key += f'_{subdir}'
        lr_str     = f'{lr:.0e}'.replace('e-0', 'e-').replace('e+0', 'e')
        model_key  = f'{model_name}_k{k}_ep{epochs}_lr{lr_str}'

        self.mode         = mode
        self.train_ratio  = train_ratio
        self.dataset_key  = dataset_key
        self.model_key    = model_key
        self.base_dir     = _EXPERIMENTS_DIR / dataset_key / model_key
        self.mp_dir       = self.base_dir / 'mp_scores'
        self.lw_dir       = self.base_dir / 'layerwise'
        self.timing_file  = self.base_dir / 'timing_log.json'
        self._meta        = {
            'dataset':     dataset,
            'classes':     list(classes),
            'n_per_class': n_per_class,
            'model_name':  model_name,
            'k':           k,
            'epochs':      epochs,
            'lr':          lr,
            'mode':        mode,
            **(extra_dataset_params or {}),
        }

        for d in (self.base_dir, self.mp_dir, self.lw_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ── dataset-size guard ─────────────────────────────────────────────────────

    @property
    def _expected_n(self):
        if self._meta['n_per_class'] is None:
            return None
        total = self._meta['n_per_class'] * len(self._meta['classes'])
        return int(total * self.train_ratio)

    def _n_ok(self, arr, label):
        try:
            n = len(arr)
        except TypeError:
            return True
        if self._expected_n is None:
            return True
        if n != self._expected_n:
            print(f'[cache] {label}: size mismatch '
                  f'({n} ≠ {self._expected_n}) — treating as cache miss.')
            return False
        return True

    # ── timing log ─────────────────────────────────────────────────────────────

    def _load_timing(self):
        if self.timing_file.exists():
            with open(self.timing_file) as f:
                return json.load(f)
        return {'training': [], 'ensemble_training': [],
                'mp_computations': {}, 'layerwise_computations': {}}

    def _save_timing(self, data):
        with open(self.timing_file, 'w') as f:
            json.dump(data, f, indent=2)

    def _log_timing(self, category, key_or_append, entry):
        data = self._load_timing()
        if category not in data:
            data[category] = {} if key_or_append is not None else []
        if isinstance(data[category], list):
            data[category].append(entry)
        else:
            data[category][key_or_append] = entry
        self._save_timing(data)

    def log_timed(self, category, key, elapsed, device=None, **extra):
        """Log a timing entry under an arbitrary category (dict-style)."""
        if device is None:
            device = _DEFAULT_DEVICE
        dev_info = _device_info(device)
        entry = {
            'device_type':  dev_info['type'],
            'hostname':     dev_info['hostname'],
            'gpu_name':     dev_info.get('gpu_name', ''),
            'chip':         dev_info.get('chip', ''),
            'time_seconds': round(elapsed, 3),
            'timestamp':    time.strftime('%Y-%m-%dT%H:%M:%S'),
            **extra,
        }
        self._log_timing(category, key, entry)
        print(f'[cache] Logged  {category}/{key}  ({_fmt_seconds(elapsed)})')

    def print_timing_table(self):
        """Print all recorded timings as a formatted table."""
        data = self._load_timing()

        rows = []

        for e in data.get('training', []):
            rows.append({
                'kind':    'train (single)',
                'model':   e.get('model_name', ''),
                'dataset': f"{e.get('dataset','')} cls={e.get('classes','')} npc={e.get('n_per_class','')}",
                't':       '—',
                'device':  e.get('device_type', ''),
                'hw':      e.get('gpu_name', e.get('chip', e.get('hostname', ''))),
                'time':    _fmt_seconds(e.get('time_seconds', 0)),
                'date':    e.get('timestamp', '')[:10],
            })

        for e in data.get('ensemble_training', []):
            rows.append({
                'kind':    f"ensemble (K={e.get('K','')})",
                'model':   e.get('model_name', ''),
                'dataset': f"{e.get('dataset','')} cls={e.get('classes','')} npc={e.get('n_per_class','')}",
                't':       '—',
                'device':  e.get('device_type', ''),
                'hw':      e.get('gpu_name', e.get('chip', e.get('hostname', ''))),
                'time':    _fmt_seconds(e.get('time_seconds', 0)),
                'date':    e.get('timestamp', '')[:10],
            })

        for k, e in data.get('mp_computations', {}).items():
            rows.append({
                'kind':    'MP scores',
                'model':   self._meta['model_name'],
                'dataset': f"{self._meta['dataset']} cls={self._meta['classes']} npc={self._meta['n_per_class']}",
                't':       k,
                'device':  e.get('device_type', ''),
                'hw':      e.get('gpu_name', e.get('chip', e.get('hostname', ''))),
                'time':    _fmt_seconds(e.get('time_seconds', 0)),
                'date':    e.get('timestamp', '')[:10],
            })

        for k, e in data.get('layerwise_computations', {}).items():
            rows.append({
                'kind':    'layerwise MP',
                'model':   self._meta['model_name'],
                'dataset': f"{self._meta['dataset']} cls={self._meta['classes']} npc={self._meta['n_per_class']}",
                't':       k,
                'device':  e.get('device_type', ''),
                'hw':      e.get('gpu_name', e.get('chip', e.get('hostname', ''))),
                'time':    _fmt_seconds(e.get('time_seconds', 0)),
                'date':    e.get('timestamp', '')[:10],
            })

        _known = {'training', 'ensemble_training', 'mp_computations', 'layerwise_computations'}
        for cat, entries in data.items():
            if cat in _known:
                continue
            if isinstance(entries, dict):
                for k, e in entries.items():
                    rows.append({
                        'kind':    cat,
                        'model':   self._meta.get('model_name', ''),
                        'dataset': f"{self._meta.get('dataset','')} npc={self._meta.get('n_per_class','')}",
                        't':       k,
                        'device':  e.get('device_type', ''),
                        'hw':      e.get('gpu_name', e.get('chip', e.get('hostname', ''))),
                        'time':    _fmt_seconds(e.get('time_seconds', 0)),
                        'date':    e.get('timestamp', '')[:10],
                    })
            elif isinstance(entries, list):
                for e in entries:
                    rows.append({
                        'kind':    cat,
                        'model':   e.get('model_name', self._meta.get('model_name', '')),
                        'dataset': f"{self._meta.get('dataset','')} npc={self._meta.get('n_per_class','')}",
                        't':       '—',
                        'device':  e.get('device_type', ''),
                        'hw':      e.get('gpu_name', e.get('chip', e.get('hostname', ''))),
                        'time':    _fmt_seconds(e.get('time_seconds', 0)),
                        'date':    e.get('timestamp', '')[:10],
                    })

        if not rows:
            print('  (no timing records yet)')
            return

        cols = ['kind', 'model', 'dataset', 't', 'device', 'hw', 'time', 'date']
        widths = {c: max(len(c), max(len(str(r[c])) for r in rows)) for c in cols}
        sep  = '+-' + '-+-'.join('-' * widths[c] for c in cols) + '-+'
        hdr  = '| ' + ' | '.join(c.upper().ljust(widths[c]) for c in cols) + ' |'

        print('\n' + sep)
        print(hdr)
        print(sep)
        for r in rows:
            print('| ' + ' | '.join(str(r[c]).ljust(widths[c]) for c in cols) + ' |')
        print(sep + '\n')

    # ── model training ─────────────────────────────────────────────────────────

    def load_or_train_model(self, model_cls, model_kwargs, X_train, y_train,
                             epochs, lr, device=None, seed=0):
        """
        Load a cached model if available, otherwise train and cache it.

        Returns (model, elapsed_seconds) — elapsed is 0.0 on a cache hit.
        """
        if device is None:
            device = _DEFAULT_DEVICE

        model_file = self.base_dir / 'model.pt'

        if model_file.exists():
            model = model_cls(**model_kwargs)
            try:
                model.load_state_dict(torch.load(model_file, map_location=device,
                                                 weights_only=True))
                model.to(device).eval()
                print(f'[cache] Loaded model  ({model_file.name})')
                return model, 0.0
            except Exception:
                print('[cache] Model file stale or architecture mismatch — retraining.')

        dev_info = _device_info(device)
        torch.manual_seed(seed)

        t0      = time.perf_counter()
        model   = model_cls(**model_kwargs)
        model   = _train(model, X_train, y_train, epochs=epochs, lr=lr, device=device)
        elapsed = time.perf_counter() - t0

        torch.save(model.state_dict(), model_file)

        entry = {
            **self._meta,
            'device_type':  dev_info['type'],
            'hostname':     dev_info['hostname'],
            'platform':     dev_info.get('platform', ''),
            'gpu_name':     dev_info.get('gpu_name', ''),
            'chip':         dev_info.get('chip', ''),
            'time_seconds': round(elapsed, 3),
            'timestamp':    time.strftime('%Y-%m-%dT%H:%M:%S'),
        }
        self._log_timing('training', None, entry)
        print(f'[cache] Training done in {_fmt_seconds(elapsed)}.')
        return model, elapsed

    # ── ensemble training ──────────────────────────────────────────────────────

    def load_or_train_ensemble(self, train_fn, X_train, y_train,
                                K=5, epochs=200, lr=1e-3, device=None,
                                model_cls=None, model_kwargs=None):
        """
        Load a saved ensemble or train a new one, recording total wall-clock time.

        Returns (ensemble, elapsed_seconds).
        """
        if device is None:
            device = _DEFAULT_DEVICE

        save_path = self.base_dir / f'ensemble_K{K}.pt'

        if save_path.exists() and model_cls is not None and model_kwargs is not None:
            state_dicts = torch.load(save_path, map_location=device)
            ensemble = []
            _arch_ok = True
            for sd in state_dicts:
                m = model_cls(**model_kwargs)
                try:
                    m.load_state_dict(sd)
                except RuntimeError:
                    print(f'[cache] Ensemble architecture mismatch in {save_path.name} '
                          f'— discarding stale cache and retraining.')
                    save_path.unlink()
                    _arch_ok = False
                    break
                m.to(device)
                m.eval()
                ensemble.append(m)
            if _arch_ok:
                print(f'[cache] Loaded ensemble  K={K}  ({save_path.name})')
                return ensemble, 0.0

        dev_info = _device_info(device)
        t0       = time.perf_counter()
        ensemble = train_fn(X_train, y_train, K=K, epochs=epochs, lr=lr, device=device)
        elapsed  = time.perf_counter() - t0

        torch.save([m.state_dict() for m in ensemble], save_path)

        entry = {
            **self._meta,
            'K':            K,
            'ensemble_epochs': epochs,
            'device_type':  dev_info['type'],
            'hostname':     dev_info['hostname'],
            'gpu_name':     dev_info.get('gpu_name', ''),
            'chip':         dev_info.get('chip', ''),
            'time_seconds': round(elapsed, 3),
            'timestamp':    time.strftime('%Y-%m-%dT%H:%M:%S'),
        }
        self._log_timing('ensemble_training', None, entry)
        print(f'[cache] Ensemble training done in {_fmt_seconds(elapsed)}.')
        return ensemble, elapsed

    # ── MP scores per t ────────────────────────────────────────────────────────

    def _mp_path(self, t_val):
        return self.mp_dir / f'{_t_key(t_val, self.mode)}.pt'

    def load_mp_scores(self, t_values):
        """
        Load cached MP scores for each t in t_values.

        Returns
        -------
        loaded  : dict {t_val: np.ndarray}  — values that were on disk
        missing : list                       — t values still to compute
        """
        loaded, missing = {}, []
        for t in t_values:
            p = self._mp_path(t)
            if p.exists():
                arr = torch.load(p, map_location='cpu')
                data = arr.numpy() if isinstance(arr, torch.Tensor) else arr
                if self._n_ok(data, f'MP scores t={t}'):
                    loaded[t] = data
                    print(f'[cache] Loaded MP scores  t={t}  mode={self.mode}  '
                          f'({p.name})')
                else:
                    missing.append(t)
            else:
                missing.append(t)

        if loaded:
            print(f'[cache] {len(loaded)} t-value(s) loaded from disk, '
                  f'{len(missing)} to compute.')
        if missing:
            print(f'[cache] Computing MP scores for t = {missing}')
        return loaded, missing

    def save_mp_scores(self, t_val, scores, elapsed_seconds, device=None):
        """Save MP scores for a single t value and record timing."""
        if device is None:
            device = _DEFAULT_DEVICE
        dev_info = _device_info(device)

        arr = torch.tensor(scores) if isinstance(scores, np.ndarray) else scores.cpu()
        torch.save(arr, self._mp_path(t_val))

        key   = _t_key(t_val, self.mode)
        entry = {
            'n_points':    int(arr.shape[0]),
            'device_type': dev_info['type'],
            'hostname':    dev_info['hostname'],
            'gpu_name':    dev_info.get('gpu_name', ''),
            'chip':        dev_info.get('chip', ''),
            'time_seconds': round(elapsed_seconds, 3),
            'timestamp':   time.strftime('%Y-%m-%dT%H:%M:%S'),
        }
        self._log_timing('mp_computations', key, entry)
        print(f'[cache] Saved MP scores  t={t_val}  ({_fmt_seconds(elapsed_seconds)})')

    # ── confidence (single-model logit scores) ─────────────────────────────────

    def _confidence_path(self):
        return self.base_dir / 'confidence_results.pt'

    def has_confidence(self):
        path = self._confidence_path()
        if not path.exists():
            return False
        try:
            result = torch.load(path, map_location='cpu')
            arr = result.get('correct', result.get('max', []))
            if isinstance(arr, torch.Tensor):
                arr = arr.numpy()
            return self._n_ok(arr, 'confidence')
        except Exception:
            return False

    def load_confidence(self):
        path = self._confidence_path()
        result = torch.load(path, map_location='cpu')
        print(f'[cache] Loaded confidence results  ({path.name})')
        return result

    def save_confidence(self, conf_results):
        torch.save(conf_results, self._confidence_path())
        print('[cache] Saved confidence results.')

    # ── Data Maps ──────────────────────────────────────────────────────────────

    def _data_maps_path(self):
        return self.base_dir / 'data_maps.pt'

    def has_data_maps(self):
        path = self._data_maps_path()
        if not path.exists():
            return False
        try:
            result = torch.load(path, map_location='cpu')
            conf = result.get('confidence', [])
            arr  = conf.numpy() if isinstance(conf, torch.Tensor) else conf
            return self._n_ok(arr, 'data_maps')
        except Exception:
            return False

    def load_data_maps(self):
        path = self._data_maps_path()
        result = torch.load(path, map_location='cpu')
        print(f'[cache] Loaded Data Maps  ({path.name})')
        return result

    def save_data_maps(self, data_maps):
        torch.save(data_maps, self._data_maps_path())
        print('[cache] Saved Data Maps.')

    # ── Memorization values ─────────────────────────────────────────────────────

    def _memorization_path(self):
        return self.base_dir / 'memorization.pt'

    def has_memorization(self):
        path = self._memorization_path()
        if not path.exists():
            return False
        try:
            result = torch.load(path, map_location='cpu')
            arr = result.numpy() if isinstance(result, torch.Tensor) else result
            return self._n_ok(arr, 'memorization')
        except Exception:
            return False

    def load_memorization(self):
        path = self._memorization_path()
        result = torch.load(path, map_location='cpu')
        arr = result.numpy() if isinstance(result, torch.Tensor) else result
        print(f'[cache] Loaded memorization scores  ({path.name})')
        return arr

    def save_memorization(self, mem_scores):
        arr = torch.tensor(mem_scores) if not isinstance(mem_scores, torch.Tensor) else mem_scores.cpu()
        torch.save(arr, self._memorization_path())
        print('[cache] Saved memorization scores.')

    # ── layerwise MP ───────────────────────────────────────────────────────────

    def _lw_path(self, t_val):
        return self.lw_dir / f'{_t_key(t_val, self.mode)}.pt'

    def has_layerwise(self, t_val):
        path = self._lw_path(t_val)
        if not path.exists():
            return False
        try:
            result = torch.load(path, map_location='cpu')
            first  = next(iter(result.values()))
            arr    = first.numpy() if isinstance(first, torch.Tensor) else first
            return self._n_ok(arr, f'layerwise t={t_val}')
        except Exception:
            return False

    def load_layerwise(self, t_val):
        path = self._lw_path(t_val)
        result = torch.load(path, map_location='cpu')
        print(f'[cache] Loaded layerwise MP  t={t_val}  mode={self.mode}  ({path.name})')
        return result

    def save_layerwise(self, t_val, layerwise, elapsed_seconds, device=None):
        if device is None:
            device = _DEFAULT_DEVICE
        dev_info = _device_info(device)

        torch.save(layerwise, self._lw_path(t_val))

        key   = _t_key(t_val, self.mode)
        entry = {
            'device_type':  dev_info['type'],
            'hostname':     dev_info['hostname'],
            'gpu_name':     dev_info.get('gpu_name', ''),
            'chip':         dev_info.get('chip', ''),
            'time_seconds': round(elapsed_seconds, 3),
            'timestamp':    time.strftime('%Y-%m-%dT%H:%M:%S'),
        }
        self._log_timing('layerwise_computations', key, entry)
        print(f'[cache] Saved layerwise MP  t={t_val}  ({_fmt_seconds(elapsed_seconds)})')

    # ── single MP scores ───────────────────────────────────────────────────────

    def load_single_mp_scores(self, t_val):
        p = self._mp_path(t_val)
        if p.exists():
            arr = torch.load(p, map_location='cpu')
            result = arr.numpy() if isinstance(arr, torch.Tensor) else arr
            if not self._n_ok(result, f'MP scores t={t_val}'):
                return None
            print(f'[cache] Loaded MP scores  t={t_val}  mode={self.mode}')
            return result
        return None

    # ── FittedMagnitudePotential weights ───────────────────────────────────────

    def _pw_path(self, t_val):
        return self.mp_dir / f'{_t_key(t_val, self.mode)}_weights.pt'

    def has_precomputed_weights(self, t_val):
        return self._pw_path(t_val).exists()

    def load_precomputed_weights(self, t_val, device):
        from magnitude_potential import FittedMagnitudePotential
        fmp = FittedMagnitudePotential.load(self._pw_path(t_val), device)
        print(f'[cache] Loaded fitted weights  t={t_val}  mode={self.mode}')
        return fmp

    def save_precomputed_weights(self, t_val, fmp, elapsed_seconds, device=None):
        self.mp_dir.mkdir(parents=True, exist_ok=True)
        fmp.save(self._pw_path(t_val))
        self._log_timing('precomputed_weights', _t_key(t_val, self.mode), {
            'time_seconds': round(elapsed_seconds, 3),
            'timestamp':    time.strftime('%Y-%m-%dT%H:%M:%S'),
        })
        print(f'[cache] Saved fitted weights  t={t_val}  ({_fmt_seconds(elapsed_seconds)})')

    # ── test MP scores ─────────────────────────────────────────────────────────

    def _test_mp_path(self, t_val):
        return self.mp_dir / f'{_t_key(t_val, self.mode)}_test.pt'

    def load_single_test_mp_scores(self, t_val):
        p = self._test_mp_path(t_val)
        if not p.exists():
            return None
        arr = torch.load(p, map_location='cpu')
        result = arr.numpy() if isinstance(arr, torch.Tensor) else arr
        print(f'[cache] Loaded test MP scores  t={t_val}  mode={self.mode}')
        return result

    def load_test_mp_scores(self, t_values):
        loaded, missing = {}, []
        for t in t_values:
            arr = self.load_single_test_mp_scores(t)
            if arr is not None:
                loaded[t] = arr
            else:
                missing.append(t)
        if loaded:
            print(f'[cache] {len(loaded)} test t-value(s) loaded, {len(missing)} to compute.')
        return loaded, missing

    def save_test_mp_scores(self, t_val, scores, elapsed_seconds, device=None):
        arr = torch.tensor(scores) if isinstance(scores, np.ndarray) else scores.cpu()
        self.mp_dir.mkdir(parents=True, exist_ok=True)
        torch.save(arr, self._test_mp_path(t_val))
        self._log_timing('test_mp_computations', _t_key(t_val, self.mode), {
            'n_points':    int(arr.shape[0]),
            'time_seconds': round(elapsed_seconds, 3),
            'timestamp':    time.strftime('%Y-%m-%dT%H:%M:%S'),
        })
        print(f'[cache] Saved test MP scores  t={t_val}  ({_fmt_seconds(elapsed_seconds)})')

    # ── distance matrix ────────────────────────────────────────────────────────

    def save_dist_matrix(self, label, X, device=None):
        """Compute pairwise L2 distance matrix for X [N, D] and save to disk."""
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)
        if device is not None:
            X = X.to(device)
        X = X.float()
        sq = (X ** 2).sum(dim=1, keepdim=True)
        dist2 = sq + sq.T - 2.0 * (X @ X.T)
        dist2 = dist2.clamp(min=0.0)
        dist = dist2.sqrt().cpu().float()
        path = self.base_dir / f'dist_{label}.pt'
        torch.save(dist, path)
        print(f'[cache] Saved distance matrix  label={label}  shape={list(dist.shape)}')

    def load_dist_matrix(self, label):
        """Load a cached distance matrix. Returns Tensor [N, N] or None."""
        path = self.base_dir / f'dist_{label}.pt'
        if path.exists():
            dist = torch.load(path, map_location='cpu')
            print(f'[cache] Loaded distance matrix  label={label}')
            return dist
        return None

    # ── layer representations ──────────────────────────────────────────────────

    def save_layer_reps(self, reps):
        """Save an OrderedDict of layer representations."""
        path = self.base_dir / 'layer_reps.pt'
        cpu_reps = {k: v.cpu() for k, v in reps.items()}
        torch.save(cpu_reps, path)
        print(f'[cache] Saved layer representations  layers={list(cpu_reps.keys())}')

    def load_layer_reps(self):
        """Load cached layer representations. Returns OrderedDict or None."""
        from collections import OrderedDict
        path = self.base_dir / 'layer_reps.pt'
        if path.exists():
            reps = torch.load(path, map_location='cpu')
            if not isinstance(reps, OrderedDict):
                reps = OrderedDict(reps)
            print(f'[cache] Loaded layer representations  layers={list(reps.keys())}')
            return reps
        return None

    # ── cache info ─────────────────────────────────────────────────────────────

    def info(self):
        """Print a summary of what is cached."""
        print(f'\n[cache] Experiment: {self.dataset_key} / {self.model_key}')
        print(f'        Directory : {self.base_dir}')

        mp_files = sorted(self.mp_dir.glob('*.pt'))
        lw_files = sorted(self.lw_dir.glob('*.pt'))

        print(f'        MP scores : {len(mp_files)} file(s)')
        for f in mp_files:
            print(f'          {f.name}')
        print(f'        Layerwise : {len(lw_files)} file(s)')
        for f in lw_files:
            print(f'          {f.name}')
        else:
            print(f'        Shadow pool  : none')
        print(f'        Confidence: {"yes" if self._confidence_path().exists() else "no"}')
        print(f'        Data Maps : {"yes" if self._data_maps_path().exists() else "no"}')
        print(f'        Memoriz.  : {"yes" if self._memorization_path().exists() else "no"}')
        print(f'        Timing    : {"yes" if self.timing_file.exists() else "no"}')
        self.print_timing_table()
