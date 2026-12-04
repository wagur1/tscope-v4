"""Domain-balanced multi-dataset sampler for T-SCOPE multi-domain training."""
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from torch.utils.data import Dataset


DEFAULT_DOMAIN_WEIGHTS: Dict[str, float] = {
    "mot17": 0.25,
    "kitti": 0.25,
    "visdrone": 0.30,
    "davis": 0.20,
}


class BalancedMultiDomainVideoDataset(Dataset):
    """
    Combines multiple RealVCMVideoDataset domain splits (`MOT17`, `KITTI`, `VisDrone-VID`, `DAVIS-2017`)
    into a single epoch-reshuffled, domain-balanced PyTorch Dataset (`set_epoch(epoch)`).
    Ensures every domain receives its target sampling proportion each epoch while cycling without
    replacement within each domain before wrapping so every sequence clip is covered uniformly.
    """

    def __init__(
        self,
        domain_datasets: Dict[str, Dataset],
        domain_weights: Optional[Dict[str, float]] = None,
        clips_per_epoch: int = 2400,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.domain_datasets: Dict[str, Dataset] = {
            k: ds for k, ds in domain_datasets.items() if len(ds) > 0
        }
        if not self.domain_datasets:
            raise ValueError("BalancedMultiDomainVideoDataset requires at least one non-empty dataset.")

        self.domain_names: List[str] = sorted(self.domain_datasets.keys())
        self.domain_to_id: Dict[str, int] = {name: i for i, name in enumerate(self.domain_names)}
        raw_w = domain_weights if domain_weights is not None else DEFAULT_DOMAIN_WEIGHTS
        weights = [max(0.0, float(raw_w.get(name, 1.0))) for name in self.domain_names]
        total_w = sum(weights)
        if total_w <= 0.0:
            weights = [1.0 / float(len(self.domain_names))] * len(self.domain_names)
        else:
            weights = [w / total_w for w in weights]
        self.domain_probs: Dict[str, float] = {
            name: w for name, w in zip(self.domain_names, weights)
        }

        self.clips_per_epoch = int(clips_per_epoch)
        self.seed = int(seed)
        self._domain_orders: Dict[str, List[int]] = {}
        self._domain_cursors: Dict[str, int] = {name: 0 for name in self.domain_names}
        self._schedule: List[Tuple[str, int]] = []
        self.set_epoch(0)

    def _refill_domain_order(self, name: str, rng: np.random.Generator) -> None:
        n = len(self.domain_datasets[name])
        perm = rng.permutation(n).tolist()
        self._domain_orders[name] = perm
        self._domain_cursors[name] = 0

    def _draw_from_domain(self, name: str, rng: np.random.Generator) -> int:
        order = self._domain_orders.get(name)
        cur = self._domain_cursors.get(name, 0)
        if order is None or cur >= len(order):
            self._refill_domain_order(name, rng)
            order = self._domain_orders[name]
            cur = 0
        idx = int(order[cur])
        self._domain_cursors[name] = cur + 1
        return idx

    def set_epoch(self, epoch: int) -> None:
        """Deterministically builds a domain-balanced clip schedule for `epoch`."""
        rng = np.random.default_rng(self.seed + int(epoch) * 7919)
        counts: Dict[str, int] = {}
        assigned = 0
        # Exact quota allocation per domain (largest-remainder rounding)
        exact = [(name, self.domain_probs[name] * self.clips_per_epoch) for name in self.domain_names]
        for name, val in exact:
            c = int(val)
            counts[name] = c
            assigned += c
        rem = self.clips_per_epoch - assigned
        if rem > 0:
            by_frac = sorted(exact, key=lambda kv: kv[1] - int(kv[1]), reverse=True)
            for i in range(rem):
                counts[by_frac[i % len(by_frac)][0]] += 1

        pairs: List[Tuple[str, int]] = []
        for name in self.domain_names:
            for _ in range(counts[name]):
                local_idx = self._draw_from_domain(name, rng)
                pairs.append((name, local_idx))

        perm = rng.permutation(len(pairs))
        self._schedule = [pairs[int(i)] for i in perm]

    def __len__(self) -> int:
        return len(self._schedule)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        domain_name, local_idx = self._schedule[idx]
        sample = dict(self.domain_datasets[domain_name][local_idx])
        sample["domain_name"] = domain_name
        sample["domain_id"] = int(self.domain_to_id[domain_name])
        return sample
