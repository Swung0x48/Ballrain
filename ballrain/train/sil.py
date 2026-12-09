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
                 max_pending: int = 20000, sector_col: int | None = None,
                 confirm_mode: str | None = None, finish_max_ms: float | None = None,
                 finish_lives_min: int | None = None,
                 score_mode: str = "adv", speed_scale_ms: float = 500.0,
                 min_speed_weight: float = 0.25, sector_max_s: dict[int, float] | None = None):
        self.capacity, self.adv_min, self.keep_min = int(capacity), float(adv_min), float(keep_min)
        self.horizon, self.max_pending = int(horizon), int(max_pending)
        mode = confirm_mode or ("checkpoint" if sector_col is not None else "horizon")
        if mode not in ("checkpoint", "horizon", "fast-clean-birth"):
            raise ValueError(f"unknown sil confirm_mode: {mode!r}")
        if score_mode not in ("adv", "finish-speed", "sector-speed"):
            raise ValueError(f"unknown sil score_mode: {score_mode!r}")
        if score_mode in ("finish-speed", "sector-speed"):
            if mode != "fast-clean-birth":
                raise ValueError(f"{score_mode} score_mode requires confirm_mode='fast-clean-birth'")
            if not float(speed_scale_ms) > 0:
                raise ValueError(f"{score_mode} score_mode requires speed_scale_ms > 0")
            if float(min_speed_weight) < 0:
                raise ValueError(f"{score_mode} score_mode requires min_speed_weight >= 0")
        self.confirm_mode = mode
        self.score_mode = score_mode
        self.speed_scale_ms = float(speed_scale_ms)
        self.min_speed_weight = float(min_speed_weight)
        self.sector_max_s: dict[int, float] = {}
        self.n_sectors = 0
        if mode == "fast-clean-birth":
            if finish_max_ms is None or not float(finish_max_ms) > 0:
                raise ValueError("fast-clean-birth requires finish_max_ms > 0")
            self.finish_max_ms = float(finish_max_ms)
            self.finish_lives_min = None if finish_lives_min is None else int(finish_lives_min)
            if score_mode == "sector-speed":
                if sector_col is None:
                    raise ValueError("sector-speed score_mode requires sector_col")
                if not isinstance(sector_max_s, dict) or not sector_max_s:
                    raise ValueError("sector-speed score_mode requires non-empty sector_max_s dict")
                parsed_sec = {int(k): float(v) for k, v in sector_max_s.items()}
                if any(k < 1 or not v > 0 for k, v in parsed_sec.items()):
                    raise ValueError("sector_max_s requires sector >= 1 and max_s > 0")
                self.sector_max_s = parsed_sec
                self.n_sectors = max(parsed_sec)
                self.sector_col = int(sector_col)
            else:
                # Only admit candidates at the end of a full clean fast birth run, never at sector boundaries.
                self.sector_col = None
        else:
            self.finish_max_ms = None if finish_max_ms is None else float(finish_max_ms)
            self.finish_lives_min = None if finish_lives_min is None else int(finish_lives_min)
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
        self.sec = np.zeros(0, np.int32)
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
        self.sec = np.concatenate([self.sec, np.zeros(len(sel), np.int32)])
        self.added += len(sel)
        self._rev += 1
        self._trim()
        return len(sel)

    def _append(self, raw, act, ret, score, sec=None):
        raw = np.asarray(raw, np.float32).reshape(len(act), -1)
        self.raw = raw if self.raw is None or len(self) == 0 else np.concatenate([self.raw, raw])
        self.act = np.concatenate([self.act, np.asarray(act, np.int64)])
        self.ret = np.concatenate([self.ret, np.asarray(ret, np.float32)])
        self.score = np.concatenate([self.score, np.asarray(score, np.float32)])
        sec_arr = np.zeros(len(act), np.int32) if sec is None else np.asarray(sec, np.int32)
        self.sec = np.concatenate([self.sec, sec_arr])
        self.added += len(act)
        self._rev += 1
        self._trim()

    def _discard_rows(self, st: dict) -> None:
        rows = st["rows"]
        if rows:
            if self.score_mode in ("finish-speed", "sector-speed"):
                self.discarded += int(st.get("count", 0))
                st["count"] = 0
            else:
                self.discarded += len(rows)
            rows.clear()
        st["ep_id"] = None

    def pending_count(self) -> int:
        if self.score_mode in ("finish-speed", "sector-speed"):
            return sum(int(v.get("count", 0)) for v in self.pending.values())
        return sum(len(v["rows"]) for v in self.pending.values())

    def _episode_qualifies(self, ep: dict | None, end_reason: str | None) -> bool:
        if self.confirm_mode != "fast-clean-birth":
            return end_reason == "LevelFinish"
        if not isinstance(ep, dict) or ep.get("end") != "LevelFinish":
            return False
        sf = ep.get("start_frame")
        if sf is None or isinstance(sf, bool) or int(sf) != 0:
            return False
        pm = ep.get("pickups_missed")
        if pm is None or isinstance(pm, bool) or int(pm) != 0:
            return False
        sr = ep.get("sr_ms_end")
        if sr is None or isinstance(sr, bool) or not (0.0 < float(sr) <= self.finish_max_ms):
            return False
        if self.finish_lives_min is not None:
            lv = ep.get("lives_end")
            if lv is None or isinstance(lv, bool) or int(lv) < self.finish_lives_min:
                return False
        return True

    def drop_worker(self, wid, copy=None) -> int:
        """Discard any pending rows belonging to (wid, copy) (or all copies for wid when copy is None)."""
        dropped = 0
        for key in list(self.pending):
            if key[0] == wid and (copy is None or key[1] == copy):
                st = self.pending.pop(key)
                n = int(st.get("count", 0)) if self.score_mode in ("finish-speed", "sector-speed") else len(st["rows"])
                if n:
                    self.discarded += n
                    dropped += n
        return dropped

    def _offer_finish_speed(self, chunks: list, raw: np.ndarray, act: np.ndarray) -> int:
        before = self.added
        committed_raw, committed_act, committed_w, committed_sec = [], [], [], []
        off = 0
        pending = self.pending
        for c in chunks:
            T = len(c["actions"]) if "actions" in c else int(c["len"])
            end_off = off + T
            if T <= 0:
                off = end_off
                continue
            key = (c.get("wid"), c.get("copy"))
            st = pending.get(key)
            if st is None:
                st = {"n": 0, "rows": [], "count": 0, "worker_uid": None, "chunk_seq": None, "ep_id": None}
                pending[key] = st
            wuid = c.get("worker_uid")
            cseq = c.get("chunk_seq")
            rows = st["rows"]
            if rows:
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
                ep_arr = None
                ep_scalar = None
                if rows and st.get("ep_id") is not None:
                    self._discard_rows(st)
            else:
                if rows and st.get("ep_id") is None:
                    self._discard_rows(st)
                if np.ndim(raw_ep_id) == 0:
                    ep_scalar = raw_ep_id.item() if isinstance(raw_ep_id, np.generic) else raw_ep_id
                    ep_arr = None
                else:
                    tmp_ep = np.asarray(raw_ep_id)
                    if len(tmp_ep) != T:
                        self._discard_rows(st)
                        ep_arr = None
                        ep_scalar = None
                    else:
                        ep_arr = tmp_ep
                        ep_scalar = None

            term_c = c.get("terminated")
            trunc_c = c.get("truncated")
            has_term = term_c is not None and bool(np.any(term_c))
            has_trunc = trunc_c is not None and bool(np.any(trunc_c))
            if not has_term and not has_trunc:
                end_list = []
            elif has_term and not has_trunc:
                end_list = np.nonzero(np.asarray(term_c, dtype=bool))[0].tolist()
            elif has_trunc and not has_term:
                end_list = np.nonzero(np.asarray(trunc_c, dtype=bool))[0].tolist()
            else:
                end_list = np.nonzero(np.asarray(term_c, dtype=bool) | np.asarray(trunc_c, dtype=bool))[0].tolist()
            n_end = len(end_list)
            if n_end:
                eps = c.get("episodes") or []
                if "end_reasons" in c and c["end_reasons"] is not None:
                    er = c["end_reasons"]
                    end_reasons = [er.get(idx) for idx in end_list]
                else:
                    end_reasons = [e.get("end") for e in eps] if len(eps) == n_end else [None] * n_end
                if "end_episodes" in c and c["end_episodes"] is not None:
                    ee = c["end_episodes"]
                    end_episodes = [ee.get(idx) for idx in end_list]
                else:
                    end_episodes = list(eps) if len(eps) == n_end else [None] * n_end
            else:
                end_reasons = []
                end_episodes = []

            if ep_arr is not None and T > 1:
                ep_diff = ep_arr[1:] != ep_arr[:-1]
                ep_ch = (np.nonzero(ep_diff)[0] + 1) if bool(np.any(ep_diff)) else ()
            else:
                ep_ch = ()
            if len(ep_ch) == 0 and n_end == 0:
                pts = (0, T)
            else:
                pts_set = {0, T}
                for x in ep_ch:
                    pts_set.add(int(x))
                for x in end_list:
                    pts_set.add(x + 1)
                pts = sorted(pts_set)

            e_ptr = 0
            for s_idx in range(len(pts) - 1):
                a, b = pts[s_idx], pts[s_idx + 1]
                if ep_arr is not None:
                    v_ep = ep_arr[a]
                    ep_seg = v_ep.item() if isinstance(v_ep, np.generic) else v_ep
                else:
                    ep_seg = ep_scalar
                if rows and ep_seg is not None and st.get("ep_id") is not None and ep_seg != st["ep_id"]:
                    self._discard_rows(st)

                is_end = (e_ptr < n_end and b - 1 == end_list[e_ptr])
                seg_raw = np.asarray(raw[off + a : off + b], dtype=np.float32)
                seg_act = np.asarray(act[off + a : off + b], dtype=np.int64)
                if is_end:
                    ep_dict = end_episodes[e_ptr]
                    ep_reason = end_reasons[e_ptr]
                    if self._episode_qualifies(ep_dict, ep_reason):
                        if rows:
                            ep_raw = np.concatenate([r[0] for r in rows] + [seg_raw], axis=0)
                            ep_act = np.concatenate([r[1] for r in rows] + [seg_act], axis=0)
                        else:
                            ep_raw = np.array(seg_raw, dtype=np.float32, copy=True)
                            ep_act = np.array(seg_act, dtype=np.int64, copy=True)
                        k = len(ep_act)
                        if self.score_mode == "sector-speed":
                            row_sec = np.rint(ep_raw[:, self.sector_col] * self.n_sectors).astype(np.int32)
                            kept_k = 0
                            for sp in (ep_dict.get("splits") or ()):
                                nxt = int(sp[0])
                                sec_k = self.n_sectors if nxt == 99 else (nxt - 1)
                                if sec_k not in self.sector_max_s:
                                    continue
                                dt_s = float(sp[1])
                                if 0.0 < dt_s <= self.sector_max_s[sec_k]:
                                    mask = (row_sec == sec_k)
                                    mk = int(mask.sum())
                                    if mk > 0:
                                        w = max(self.min_speed_weight,
                                                (self.sector_max_s[sec_k] - dt_s) * 1000.0 / self.speed_scale_ms)
                                        committed_raw.append(ep_raw[mask])
                                        committed_act.append(ep_act[mask])
                                        committed_w.append(np.full(mk, w, dtype=np.float32))
                                        committed_sec.append(np.full(mk, sec_k, dtype=np.int32))
                                        kept_k += mk
                            self.confirmed += kept_k
                            self.discarded += (k - kept_k)
                        elif k:
                            sr_ms = float(ep_dict["sr_ms_end"])
                            w = max(self.min_speed_weight, (self.finish_max_ms - sr_ms) / self.speed_scale_ms)
                            self.confirmed += k
                            committed_raw.append(ep_raw)
                            committed_act.append(ep_act)
                            committed_w.append(np.full(k, w, dtype=np.float32))
                            committed_sec.append(np.zeros(k, dtype=np.int32))
                        rows.clear()
                        st["count"] = 0
                    else:
                        self.discarded += int(st.get("count", 0)) + (b - a)
                        rows.clear()
                        st["count"] = 0
                    st["ep_id"] = None
                    e_ptr += 1
                else:
                    seg_len = b - a
                    if seg_len > 0:
                        rows.append((np.array(seg_raw, dtype=np.float32, copy=True),
                                     np.array(seg_act, dtype=np.int64, copy=True)))
                        st["count"] = int(st.get("count", 0)) + seg_len
                        if ep_seg is not None:
                            st["ep_id"] = ep_seg
                        while st["count"] > self.max_pending and rows:
                            excess = st["count"] - self.max_pending
                            head_raw, head_act = rows[0]
                            hlen = len(head_act)
                            if hlen <= excess:
                                rows.pop(0)
                                st["count"] -= hlen
                                self.discarded += hlen
                            else:
                                rows[0] = (head_raw[excess:], head_act[excess:])
                                st["count"] -= excess
                                self.discarded += excess

            if not rows:
                pending.pop(key, None)
            off = end_off

        if committed_act:
            all_raw = np.concatenate(committed_raw, axis=0)
            all_act = np.concatenate(committed_act, axis=0)
            all_w = np.concatenate(committed_w, axis=0)
            all_sec = np.concatenate(committed_sec, axis=0)
            self._append(all_raw, all_act, all_w, all_w, sec=all_sec)
        return self.added - before

    def offer(self, chunks: list, raw: np.ndarray, act: np.ndarray, ret: np.ndarray, adv: np.ndarray,
              adv_std: float) -> int:
        """The batch's rows in chunk order (the chunks' rows concatenated, as in the PPO batch). Rows above the
        threshold become pending candidates of their worker; a candidate is confirmed (enters the buffer) after
        `horizon` further rows of its life, or when that life ends with LevelFinish; it is dropped when the life ends
        any other way first (death, stall, cap, error). Chunks of one worker must come in order; worker restarts
        (`worker_uid`), chunk gaps (`chunk_seq`), or life changes (`episode_id`) discard any prior pending rows for
        that worker key. Returns the rows confirmed by this call."""
        if self.score_mode in ("finish-speed", "sector-speed"):
            return self._offer_finish_speed(chunks, raw, act)
        thr = self.adv_min * adv_std if adv_std > 0 else np.inf
        before = self.added
        committed = []
        off = 0
        sec_col = self.sector_col
        horizon = self.horizon
        cand_all = np.flatnonzero(adv > thr).tolist() if np.isfinite(thr) else []
        n_cand_all = len(cand_all)
        all_c_ptr = 0
        pending = self.pending
        sec_col_arr = raw[:, sec_col] if (sec_col is not None and len(raw)) else None
        for c in chunks:
            T = len(c["actions"]) if "actions" in c else int(c["len"])
            end_off = off + T
            c_start = all_c_ptr
            while all_c_ptr < n_cand_all and cand_all[all_c_ptr] < end_off:
                all_c_ptr += 1
            n_cand = all_c_ptr - c_start
            key = (c.get("wid"), c.get("copy"))
            st = pending.get(key)
            if st is None and n_cand == 0:
                off = end_off
                continue
            if st is None:
                st = {"n": 0, "rows": [], "worker_uid": None, "chunk_seq": None, "ep_id": None}
                pending[key] = st
            wuid = c.get("worker_uid")
            cseq = c.get("chunk_seq")
            rows = st["rows"]
            if rows:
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
                ep_arr = None
                ep_scalar = None
                if rows and st.get("ep_id") is not None:
                    self._discard_rows(st)
            else:
                if rows and st.get("ep_id") is None:
                    self._discard_rows(st)
                if np.ndim(raw_ep_id) == 0:
                    ep_scalar = raw_ep_id.item() if isinstance(raw_ep_id, np.generic) else raw_ep_id
                    ep_arr = None
                else:
                    tmp_ep = np.asarray(raw_ep_id)
                    if len(tmp_ep) != T:
                        self._discard_rows(st)
                        ep_arr = None
                        ep_scalar = None
                    else:
                        ep_arr = tmp_ep
                        ep_scalar = None

            if not rows and n_cand == 0:
                pending.pop(key, None)
                off = end_off
                continue

            term_c = c.get("terminated")
            trunc_c = c.get("truncated")
            has_term = term_c is not None and bool(np.any(term_c))
            has_trunc = trunc_c is not None and bool(np.any(trunc_c))
            if not has_term and not has_trunc:
                end_list = []
            elif has_term and not has_trunc:
                end_list = np.nonzero(np.asarray(term_c, dtype=bool))[0].tolist()
            elif has_trunc and not has_term:
                end_list = np.nonzero(np.asarray(trunc_c, dtype=bool))[0].tolist()
            else:
                end_list = np.nonzero(np.asarray(term_c, dtype=bool) | np.asarray(trunc_c, dtype=bool))[0].tolist()
            n_end = len(end_list)
            if n_end:
                eps = c.get("episodes") or []
                if "end_reasons" in c and c["end_reasons"] is not None:
                    er = c["end_reasons"]
                    end_reasons = [er.get(idx) for idx in end_list]
                else:
                    end_reasons = [e.get("end") for e in eps] if len(eps) == n_end else [None] * n_end
                if "end_episodes" in c and c["end_episodes"] is not None:
                    ee = c["end_episodes"]
                    end_episodes = [ee.get(idx) for idx in end_list]
                else:
                    end_episodes = list(eps) if len(eps) == n_end else [None] * n_end
            else:
                end_reasons = []
                end_episodes = []

            if T > 0:
                sec_c = sec_col_arr[off:end_off] if sec_col_arr is not None else None
                if ep_arr is not None and T > 1:
                    ep_diff = ep_arr[1:] != ep_arr[:-1]
                    ep_ch = (np.nonzero(ep_diff)[0] + 1) if bool(np.any(ep_diff)) else ()
                else:
                    ep_ch = ()
                if len(ep_ch) == 0 and n_end == 0:
                    pts = (0, T)
                else:
                    pts_set = {0, T}
                    for x in ep_ch:
                        pts_set.add(int(x))
                    for x in end_list:
                        pts_set.add(x + 1)
                    pts = sorted(pts_set)
                c_ptr = c_start
                e_ptr = 0

                for s_idx in range(len(pts) - 1):
                    a, b = pts[s_idx], pts[s_idx + 1]
                    if ep_arr is not None:
                        v_ep = ep_arr[a]
                        ep_seg = v_ep.item() if isinstance(v_ep, np.generic) else v_ep
                    else:
                        ep_seg = ep_scalar
                    if rows and ep_seg is not None and st.get("ep_id") is not None and ep_seg != st["ep_id"]:
                        self._discard_rows(st)

                    is_end = e_ptr < n_end and end_list[e_ptr] == b - 1
                    non_end_hi = b - 1 if is_end else b

                    if non_end_hi > a:
                        n_pre = non_end_hi - a
                        if self.confirm_mode == "fast-clean-birth":
                            while c_ptr < all_c_ptr and cand_all[c_ptr] - off < non_end_hi:
                                i = cand_all[c_ptr]
                                c_ptr += 1
                                rows.append([0, i, int(act[i]), float(ret[i]), float(adv[i] / adv_std)])
                                if ep_seg is not None:
                                    st["ep_id"] = ep_seg
                            st["n"] += n_pre
                        elif sec_c is not None:
                            seg_max = float(sec_c[a:non_end_hi].max()) if (rows or c_ptr < all_c_ptr) else -np.inf
                            prev_t = a
                            while c_ptr < all_c_ptr and cand_all[c_ptr] - off < non_end_hi:
                                i = cand_all[c_ptr]
                                t = i - off
                                c_ptr += 1
                                if rows and t > prev_t and rows[0][0] < seg_max - 1e-6:
                                    limit = float(sec_c[prev_t:t].max()) - 1e-6
                                    k = 0
                                    nr = len(rows)
                                    while k < nr and rows[k][0] < limit:
                                        k += 1
                                    if k:
                                        self.confirmed += k
                                        committed.extend(rows[:k])
                                        del rows[:k]
                                        if not rows:
                                            st["ep_id"] = None
                                key_t = float(sec_c[t])
                                rows.append([key_t, i, int(act[i]), float(ret[i]), float(adv[i] / adv_std)])
                                if ep_seg is not None:
                                    st["ep_id"] = ep_seg
                                if len(rows) > 1 and rows[0][0] < key_t - 1e-6:
                                    limit = key_t - 1e-6
                                    k = 0
                                    nr = len(rows)
                                    while k < nr and rows[k][0] < limit:
                                        k += 1
                                    if k:
                                        self.confirmed += k
                                        committed.extend(rows[:k])
                                        del rows[:k]
                                        if not rows:
                                            st["ep_id"] = None
                                prev_t = t + 1
                            if rows and non_end_hi > prev_t and rows[0][0] < seg_max - 1e-6:
                                limit = float(sec_c[prev_t:non_end_hi].max()) - 1e-6
                                k = 0
                                nr = len(rows)
                                while k < nr and rows[k][0] < limit:
                                    k += 1
                                if k:
                                    self.confirmed += k
                                    committed.extend(rows[:k])
                                    del rows[:k]
                                    if not rows:
                                        st["ep_id"] = None
                            st["n"] += n_pre
                        else:
                            prev_t = a
                            n_base = st["n"]
                            while c_ptr < all_c_ptr and cand_all[c_ptr] - off < non_end_hi:
                                i = cand_all[c_ptr]
                                t = i - off
                                c_ptr += 1
                                if rows and t > prev_t:
                                    n_cur = n_base + (t - a)
                                    k = 0
                                    nr = len(rows)
                                    while k < nr and rows[k][0] <= n_cur:
                                        k += 1
                                    if k:
                                        self.confirmed += k
                                        committed.extend(rows[:k])
                                        del rows[:k]
                                        if not rows:
                                            st["ep_id"] = None
                                n_at = n_base + (t - a) + 1
                                rows.append([n_at + horizon, i, int(act[i]), float(ret[i]), float(adv[i] / adv_std)])
                                if ep_seg is not None:
                                    st["ep_id"] = ep_seg
                                k = 0
                                nr = len(rows)
                                while k < nr and rows[k][0] <= n_at:
                                    k += 1
                                if k:
                                    self.confirmed += k
                                    committed.extend(rows[:k])
                                    del rows[:k]
                                    if not rows:
                                        st["ep_id"] = None
                                prev_t = t + 1
                            n_end_seg = n_base + n_pre
                            if rows and non_end_hi > prev_t:
                                k = 0
                                nr = len(rows)
                                while k < nr and rows[k][0] <= n_end_seg:
                                    k += 1
                                if k:
                                    self.confirmed += k
                                    committed.extend(rows[:k])
                                    del rows[:k]
                                    if not rows:
                                        st["ep_id"] = None
                            st["n"] = n_end_seg

                    if is_end:
                        t_end = b - 1
                        st["n"] += 1
                        if c_ptr < all_c_ptr and cand_all[c_ptr] - off == t_end:
                            i = cand_all[c_ptr]
                            c_ptr += 1
                            if self.confirm_mode == "fast-clean-birth":
                                key_t = 0
                            elif sec_c is not None:
                                key_t = float(sec_c[t_end])
                            else:
                                key_t = st["n"] + horizon
                            rows.append([key_t, i, int(act[i]), float(ret[i]), float(adv[i] / adv_std)])
                            if ep_seg is not None:
                                st["ep_id"] = ep_seg
                        if rows:
                            if self._episode_qualifies(end_episodes[e_ptr], end_reasons[e_ptr]):
                                self.confirmed += len(rows)
                                committed.extend(rows)
                            else:
                                self.discarded += len(rows)
                            rows.clear()
                        st["ep_id"] = None
                        e_ptr += 1

            if len(rows) > self.max_pending:  # a worker that stopped sending: forget its oldest candidates
                self.discarded += len(rows) - self.max_pending
                del rows[:len(rows) - self.max_pending]
            for r in rows:
                if isinstance(r[1], int):
                    # Store compact owned float32 copies so pending rows never pin the full batch raw array.
                    r[1] = np.array(raw[r[1]], dtype=np.float32, copy=True)
            if not rows:
                pending.pop(key, None)
            off = end_off
        if committed:
            if all(isinstance(r[1], int) for r in committed):
                c_raw = raw[np.asarray([r[1] for r in committed], dtype=np.intp)]
            else:
                c_raw = np.stack([raw[r[1]] if isinstance(r[1], int) else r[1] for r in committed])
            self._append(
                c_raw,
                [r[2] for r in committed],
                [r[3] for r in committed],
                [r[4] for r in committed],
            )
        return self.added - before

    def _commit(self, rows):
        self.confirmed += len(rows)
        self._append(np.stack([r[1] for r in rows]), [r[2] for r in rows], [r[3] for r in rows], [r[4] for r in rows])

    def _trim(self):
        if self.score_mode == "sector-speed" and self.sector_max_s:
            per_sec = max(1, self.capacity // len(self.sector_max_s))
            parts = []
            trimmed = False
            for s in sorted(self.sector_max_s):
                idx_s = np.flatnonzero(self.sec == s)
                if len(idx_s) > per_sec:
                    top = np.argpartition(-self.score[idx_s], per_sec - 1)[:per_sec]
                    parts.append(idx_s[top])
                    trimmed = True
                elif len(idx_s):
                    parts.append(idx_s)
            if trimmed:
                keep = np.sort(np.concatenate(parts)) if parts else np.zeros(0, np.intp)
                self._take(keep)
            return
        if len(self) > self.capacity:
            keep = np.sort(np.argpartition(-self.score, self.capacity - 1)[:self.capacity])
            self._take(keep)

    def _take(self, idx):
        self.raw, self.act, self.ret, self.score, self.sec = (
            self.raw[idx], self.act[idx], self.ret[idx], self.score[idx], self.sec[idx],
        )
        self._rev += 1

    def refresh(self, value_fn, obs_n: np.ndarray, adv_std: float, chunk: int = 16384) -> int:
        """Re-score with the current value head (value_fn: normalised obs -> values) and drop the rows that no longer
        beat it by keep_min; returns how many were dropped."""
        if self.score_mode in ("finish-speed", "sector-speed"):
            return 0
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
