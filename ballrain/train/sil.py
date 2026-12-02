"""Self-imitation (train_m2 --sil-coef): the policy re-learns its own actions that turned out better than expected.

After the GAE of each batch, the rows whose advantage is above `adv_min` batch standard deviations (an action followed
by more return than the value head predicted: e.g. a life that flies over the stone transformer where nearly all fail)
become candidates. A candidate enters the buffer of (raw observation, action, return) only once its own life has
reached the next checkpoint (a later sector in the observation, sector_col; the default of train_m2) or finished the
level, or (without sector_col) gone on for `horizon` more steps without ending (offer(): the worker's later rows and
chunks are followed, per worker); a life that dies, stalls or is cut off within the horizon takes its pending
candidates with it. The lambda-return only sees a short way ahead, so without this a life that flies past the
transformer and falls two seconds later would look good at the jump (user, 2026-11-25: learn only real successes). Before every update the buffer is re-scored with the current
value head: a row whose return no longer beats V(s) by `keep_min` advantage standard deviations is dropped (the policy
and value have caught up), and the buffer keeps the `capacity` best rows. Rows stay for as long as they are still
better than expected, so a rare success is replayed for many updates, not only in the batch it came in.

The loss term (ballrain.train.ppo.ppo_update, Oh et al. 2018, "Self-Imitation Learning", with lambda-returns):
    w = clamp((R - V(s)) / adv_std, 0, w_max)            (V(s) detached; adv_std of the current batch)
    L = coef * ( -mean(w * log pi(a|s)) + vcoef * 0.5 * mean(clamp(R - V(s), 0)^2) / adv_std^2 )
on a random `batch` of buffer rows per minibatch. Only better-than-expected outcomes push: a row that fell below V(s)
contributes nothing. Generic: no level, sector or route knowledge; the reward decides what is good (a life that flies
past the transformer and falls has a death penalty and a low return, so it is not imitated)."""
from __future__ import annotations

import numpy as np
import torch


class SILBuffer:
    def __init__(self, capacity: int = 65536, adv_min: float = 2.0, keep_min: float = 0.1, horizon: int = 0,
                 max_pending: int = 20000, sector_col: int | None = None):
        self.capacity, self.adv_min, self.keep_min = int(capacity), float(adv_min), float(keep_min)
        self.horizon, self.max_pending = int(horizon), int(max_pending)
        # sector_col: column of the raw observation that holds the sector (FeatureConfig layout "sector"). When set, a
        # candidate is confirmed only when a later row of its life shows a higher sector (the life reached the next
        # checkpoint) or the life finishes the level; `horizon` is then not used (user, 2026-11-25)
        self.sector_col = None if sector_col is None else int(sector_col)
        self.pending: dict = {}  # worker key -> {"n": rows seen, "rows": [[due, raw, act, ret, score], ...]}
        self.confirmed = self.discarded = 0  # candidates that survived their horizon / died with their life
        self.raw = None  # (n, n_obs) float32
        self.act = np.zeros(0, np.int64)
        self.ret = np.zeros(0, np.float32)
        self.score = np.zeros(0, np.float32)  # (R - V) / adv_std at the last refresh
        self.added = 0  # rows taken in since the start (statistics)
        self._rev = 0  # bumped whenever buffer rows change (for GPU-resident mirrors)

    def __len__(self) -> int:
        return len(self.act)

    def add(self, raw: np.ndarray, act: np.ndarray, ret: np.ndarray, adv: np.ndarray, adv_std: float) -> int:
        """Take in the rows of a batch whose advantage is above adv_min * adv_std; returns how many."""
        if not adv_std > 0:
            return 0
        sel = np.flatnonzero(adv > self.adv_min * adv_std)
        if len(sel) == 0:
            return 0
        r = np.asarray(raw[sel], np.float32)
        self.raw = r if self.raw is None or len(self) == 0 else np.concatenate([self.raw, r])
        self.act = np.concatenate([self.act, np.asarray(act[sel], np.int64)])
        self.ret = np.concatenate([self.ret, np.asarray(ret[sel], np.float32)])
        self.score = np.concatenate([self.score, (np.asarray(adv[sel], np.float32) / adv_std)])
        self.added += len(sel)
        self._rev += 1
        self._trim()
        return len(sel)

    def _append(self, raw, act, ret, score):
        raw = np.asarray(raw, np.float32).reshape(len(act), -1)
        self.raw = raw if self.raw is None or len(self) == 0 else np.concatenate([self.raw, raw])
        self.act = np.concatenate([self.act, np.asarray(act, np.int64)])
        self.ret = np.concatenate([self.ret, np.asarray(ret, np.float32)])
        self.score = np.concatenate([self.score, np.asarray(score, np.float32)])
        self.added += len(act)
        self._rev += 1
        self._trim()

    def _discard_rows(self, st: dict) -> None:
        rows = st["rows"]
        if rows:
            self.discarded += len(rows)
            rows.clear()
        st["ep_id"] = None

    def drop_worker(self, wid, copy=None) -> int:
        """Discard any pending rows belonging to (wid, copy) (or all copies for wid when copy is None)."""
        dropped = 0
        for key in list(self.pending):
            if key[0] == wid and (copy is None or key[1] == copy):
                st = self.pending.pop(key)
                n = len(st["rows"])
                if n:
                    self.discarded += n
                    dropped += n
        return dropped

    def offer(self, chunks: list, raw: np.ndarray, act: np.ndarray, ret: np.ndarray, adv: np.ndarray,
              adv_std: float) -> int:
        """The batch's rows in chunk order (the chunks' rows concatenated, as in the PPO batch). Rows above the
        threshold become pending candidates of their worker; a candidate is confirmed (enters the buffer) after
        `horizon` further rows of its life, or when that life ends with LevelFinish; it is dropped when the life ends
        any other way first (death, stall, cap, error). Chunks of one worker must come in order; worker restarts
        (`worker_uid`), chunk gaps (`chunk_seq`), or life changes (`episode_id`) discard any prior pending rows for
        that worker key. Returns the rows confirmed by this call."""
        thr = self.adv_min * adv_std if adv_std > 0 else np.inf
        before = self.added
        committed = []
        off = 0
        for c in chunks:
            T = len(c["actions"])
            key = (c.get("wid"), c.get("copy"))
            st = self.pending.get(key)
            cand_arr = np.flatnonzero(adv[off:off + T] > thr)
            if st is None and len(cand_arr) == 0:
                off += T
                continue
            if st is None:
                st = {"n": 0, "rows": [], "worker_uid": None, "chunk_seq": None, "ep_id": None}
                self.pending[key] = st
            wuid = c.get("worker_uid")
            cseq = c.get("chunk_seq")
            if st["rows"]:
                if wuid != st.get("worker_uid"):
                    self._discard_rows(st)
                elif cseq is not None or st.get("chunk_seq") is not None:
                    prev_seq = st.get("chunk_seq")
                    if cseq is None or prev_seq is None or int(cseq) != int(prev_seq) + 1:
                        self._discard_rows(st)
            st["worker_uid"] = wuid
            st["chunk_seq"] = None if cseq is None else int(cseq)

            raw_ep_id = c.get("episode_id")
            if raw_ep_id is None:
                ep_ids = None
                if st["rows"] and st.get("ep_id") is not None:
                    self._discard_rows(st)
            else:
                if st["rows"] and st.get("ep_id") is None:
                    self._discard_rows(st)
                if np.ndim(raw_ep_id) == 0:
                    ep_val = raw_ep_id.item() if isinstance(raw_ep_id, np.generic) else raw_ep_id
                    ep_ids = [ep_val] * T
                else:
                    ep_arr = np.asarray(raw_ep_id)
                    if len(ep_arr) != T:
                        self._discard_rows(st)
                        ep_ids = None
                    else:
                        ep_ids = ep_arr.tolist()

            rows = st["rows"]
            if not rows and len(cand_arr) == 0:
                self.pending.pop(key, None)
                off += T
                continue

            ends = np.flatnonzero(np.asarray(c.get("terminated", np.zeros(T, bool)))
                                  | np.asarray(c.get("truncated", np.zeros(T, bool))))
            if "end_reasons" in c and c["end_reasons"] is not None:
                er = c["end_reasons"]
                end_at = {int(idx): er.get(int(idx)) for idx in ends.tolist()}
            else:
                eps = c.get("episodes") or []
                reasons = [e.get("end") for e in eps] if len(eps) == len(ends) else [None] * len(ends)
                end_at = dict(zip(ends.tolist(), reasons))
            cand = set(cand_arr.tolist())
            for t in range(T):
                ep_t = None if ep_ids is None else ep_ids[t]
                if rows and ep_t is not None and st.get("ep_id") is not None and ep_t != st["ep_id"]:
                    self._discard_rows(st)
                st["n"] += 1
                i = off + t
                if t in cand:
                    key_t = float(raw[i, self.sector_col]) if self.sector_col is not None else st["n"] + self.horizon
                    # Store compact owned float32 copies so pending rows never pin the full batch raw array.
                    rows.append([key_t, np.array(raw[i], dtype=np.float32, copy=True), int(act[i]), float(ret[i]),
                                 float(adv[i] / adv_std)])
                    if ep_t is not None:
                        st["ep_id"] = ep_t
                if t in end_at:  # the life ends at this row: its candidates are confirmed or dropped together
                    if rows:
                        if end_at[t] == "LevelFinish":
                            self.confirmed += len(rows)
                            committed.extend(rows)
                        else:
                            self.discarded += len(rows)
                        rows.clear()
                    st["ep_id"] = None
                    continue
                k = 0
                if self.sector_col is not None:  # confirmed once the life is in a later sector than the candidate
                    sec = float(raw[i, self.sector_col])
                    while k < len(rows) and rows[k][0] < sec - 1e-6:
                        k += 1
                else:
                    while k < len(rows) and rows[k][0] <= st["n"]:
                        k += 1
                if k:
                    self.confirmed += k
                    committed.extend(rows[:k])
                    del rows[:k]
                    if not rows:
                        st["ep_id"] = None
            if len(rows) > self.max_pending:  # a worker that stopped sending: forget its oldest candidates
                self.discarded += len(rows) - self.max_pending
                del rows[:len(rows) - self.max_pending]
            if not rows:
                self.pending.pop(key, None)
            off += T
        if committed:
            self._append(np.stack([r[1] for r in committed]), [r[2] for r in committed], [r[3] for r in committed],
                         [r[4] for r in committed])
        return self.added - before

    def _commit(self, rows):
        self.confirmed += len(rows)
        self._append(np.stack([r[1] for r in rows]), [r[2] for r in rows], [r[3] for r in rows], [r[4] for r in rows])

    def _trim(self):
        if len(self) > self.capacity:
            keep = np.sort(np.argpartition(-self.score, self.capacity - 1)[:self.capacity])
            self._take(keep)

    def _take(self, idx):
        self.raw, self.act, self.ret, self.score = self.raw[idx], self.act[idx], self.ret[idx], self.score[idx]
        self._rev += 1

    def refresh(self, value_fn, obs_n: np.ndarray, adv_std: float, chunk: int = 16384) -> int:
        """Re-score with the current value head (value_fn: normalised obs -> values) and drop the rows that no longer
        beat it by keep_min; returns how many were dropped."""
        if len(self) == 0 or not adv_std > 0:
            return 0
        v = np.concatenate([value_fn(obs_n[i:i + chunk]) for i in range(0, len(obs_n), chunk)])
        self.score = ((self.ret - v) / adv_std).astype(np.float32)
        keep = np.flatnonzero(self.score > self.keep_min)
        dropped = len(self) - len(keep)
        if dropped:
            self._take(keep)
        return dropped


def value_fn(model, device="cpu"):
    def f(x) -> np.ndarray:
        with torch.no_grad():
            t = torch.as_tensor(x, device=device)
            v = model.v(t).squeeze(-1) if hasattr(model, "v") else model(t)[1]
        return v.float().cpu().numpy()
    return f
