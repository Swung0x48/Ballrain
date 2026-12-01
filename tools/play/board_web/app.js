"use strict";
// 动态起步 pages (one page, the view drawn from the path):
//   /rollingstart                    -> the boards (one per category)
//   /rollingstart/recent             -> every recorded round, newest first
//   /rollingstart/players/<forum id> -> one player's rounds
//   /rollingstart/rounds/<id>        -> one round: top view with 2D playback, speed, keys, segments
// Data from the API under /v1/rollingstart. Old /leaderboard#... links arrive here with their fragment and are mapped.
// Links inside these pages move with history.pushState (no reload: the index stays loaded).
// Every name or text from the data goes in with textContent (never innerHTML).
const API = "/v1/rollingstart";
const PAGE = "/rollingstart";
const DELTA_S = 3.7878787517547607 / 1000;
const KEYS = [["↑", 1], ["↓", 2], ["←", 4], ["→", 8], ["Shift", 16], ["空格", 32], ["Q", 64]];
let IDX = null, GEOM = null, PLAYERS = {};
const $view = () => document.getElementById("view");

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined) continue;
    if (k === "text") e.textContent = v;
    else if (k === "cls") e.className = v;
    else e.setAttribute(k, v);
  }
  for (const c of kids) if (c !== null && c !== undefined) e.append(c.nodeType ? c : document.createTextNode(String(c)));
  return e;
}
const fmt = (v, d = 3) => (v === null || v === undefined ? "—" : Number(v).toFixed(d));
const day = (t) => (t ? `${t.slice(4, 6)}-${t.slice(6, 8)} ${t.slice(9, 11)}:${t.slice(11, 13)}` : "");

function playerCell(fid) {
  const p = PLAYERS[fid];
  if (!p) return el("span", { text: `#${fid}` });
  const a = el("a", { href: `${PAGE}/players/${fid}`, text: p.nickname || p.username });
  const u = el("a", { cls: "user", href: `https://forum.ballance.top/u/${encodeURIComponent(p.username)}`, target: "_blank",
                      rel: "noopener noreferrer", text: `@${p.username}` });
  return el("span", {}, a, u);
}

async function load() {
  const get = async (res) => (await fetch(`${API}/${res}`, { cache: "no-cache" })).json();
  const [lb, pl, rr] = await Promise.all([get("leaderboard"), get("players"), get("rounds")]);
  IDX = { updated: lb.updated, tz: lb.tz, tasks: lb.categories || [], history: rr.rounds || [] };
  PLAYERS = Object.fromEntries((pl.players || []).map((p) => [p.forum_id, p]));
  document.getElementById("updated").textContent = `数据更新于 ${IDX.updated}（${IDX.tz}）`;
}

function catName(e) { return e.category || "—"; } // players see the category only (HS01, ...)

// ------------------------------------------------------------------ F1 timing helpers (刷紫 = 全场最佳, 刷绿 = 个人最佳)
const F1_NAMES = { P: "刷紫 · 全场最快", G: "刷绿 · 个人最佳", Y: "常规完赛", O: "离开参考线" };

function computeLapBests() {
  // Per category: overall best & per-player best HS (higher better) and SR (lower better) across ranked rounds
  const ov = {}, pb = {};
  for (const e of (IDX && IDX.history) || []) {
    if (!e.ranked || !e.finished) continue;
    const cat = catName(e), fid = String(e.forum_id);
    const o = ov[cat] || (ov[cat] = { hs: null, sr: null });
    const p = (pb[cat] || (pb[cat] = {}))[fid] || (pb[cat][fid] = { hs: null, sr: null });
    if (e.hs !== null && e.hs !== undefined) {
      if (o.hs === null || e.hs > o.hs) o.hs = e.hs;
      if (p.hs === null || e.hs > p.hs) p.hs = e.hs;
    }
    if (e.sr !== null && e.sr !== undefined) {
      if (o.sr === null || e.sr < o.sr) o.sr = e.sr;
      if (p.sr === null || e.sr < p.sr) p.sr = e.sr;
    }
  }
  return { ov, pb };
}

function lapGrade(e, kind, bests) {
  if (!e || !e.ranked || !e.finished) return "";
  const val = e[kind];
  if (val === null || val === undefined) return "";
  const cat = catName(e), fid = String(e.forum_id);
  const o = bests.ov[cat], p = bests.pb[cat] && bests.pb[cat][fid];
  if (kind === "hs") {
    if (o && o.hs !== null && val >= o.hs) return "P";
    if (p && p.hs !== null && val >= p.hs) return "G";
  } else {
    if (o && o.sr !== null && val <= o.sr + 0.0005) return "P";
    if (p && p.sr !== null && val <= p.sr + 0.0005) return "G";
  }
  return "";
}

function f1ValEl(text, grade, label) {
  if (!grade) return document.createTextNode(text);
  return el("span", { cls: `f1-val ${grade}`, title: `${label}：${F1_NAMES[grade]}`, text });
}

function f1StripEl(items) {
  if (!items || !items.length) return el("span", { cls: "user", text: "—" });
  const box = el("span", { cls: "f1-strip" });
  for (const [lbl, code, t] of items) {
    const tip = `${lbl}：${t !== null && t !== undefined ? `${fmt(t, 2)} s` : "—"}（${F1_NAMES[code] || ""}）`;
    box.append(el("i", { cls: code, title: tip }));
  }
  return box;
}

function f1LegendEl(withOff = true) {
  const wrap = el("div", { cls: "f1-legend" },
    el("span", {}, el("i", { cls: "f1-dot P" }), "刷紫 = 全场最快"),
    el("span", {}, el("i", { cls: "f1-dot G" }), "刷绿 = 个人最佳"),
    el("span", {}, el("i", { cls: "f1-dot Y" }), "常规完赛"));
  if (withOff) wrap.append(el("span", {}, el("i", { cls: "f1-dot O" }), "离开参考线"));
  return wrap;
}

function segBestFor(cat) {
  const t = ((IDX && IDX.tasks) || []).find((x) => x.id === cat || x.name === cat);
  return (t && t.seg_best) || { overall: {}, players: {} };
}

function playerShortName(fid) {
  const p = PLAYERS[fid];
  return p ? (p.nickname || p.username) : `#${fid}`;
}

// ------------------------------------------------------------------ views
function viewBoards() {
  const v = $view(); v.replaceChildren();
  const bests = computeLapBests();
  for (const t of IDX.tasks || []) {
    const sec = el("section", { cls: "sec" });
    sec.append(el("h2", { cls: "plank" }, el("span", { text: t.name }), el("span", { cls: "where", text: t.where })));
    const box = el("div", { cls: "stone" });
    const hs = t.goal === "HS";
    const tb = el("table");
    tb.append(el("tr", {}, el("th", { text: "#" }), el("th", { text: "玩家" }), el("th", { cls: "num", text: hs ? "HS" : "SR" }),
      el("th", { cls: "num", text: hs ? "SR" : "HS" }), el("th", { text: "分段" }), el("th", { cls: "num", text: "前缀用时" }),
      el("th", { cls: "num", text: "接手后用时" }), el("th", { text: "日期" }), el("th", { text: "" })));
    t.board.forEach((e, i) => {
      const gHs = lapGrade(e, "hs", bests), gSr = lapGrade(e, "sr", bests);
      const c1 = hs ? f1ValEl(String(e.hs), gHs, "HS") : f1ValEl(fmt(e.sr), gSr, "SR");
      const c2 = hs ? f1ValEl(fmt(e.sr), gSr, "SR") : f1ValEl(String(e.hs ?? "—"), gHs, "HS");
      tb.append(el("tr", {}, el("td", {}, el("span", { cls: "rank", text: String(i + 1) })), el("td", {}, playerCell(e.forum_id)),
        el("td", { cls: "num" }, c1), el("td", { cls: "num" }, c2),
        el("td", {}, f1StripEl(e.f1)),
        el("td", { cls: "num", text: e.handover_sr !== null && e.handover_sr !== undefined ? `${fmt(e.handover_sr, 2)} s` : "—" }),
        el("td", { cls: "num", text: `${fmt(e.player_s, 2)} s` }), el("td", { text: day(e.time) }),
        el("td", {}, el("a", { href: `${PAGE}/rounds/${e.id}`, text: "看这局" }))));
    });
    if (!t.board.length) tb.append(el("tr", {}, el("td", { colspan: "9", cls: "empty", text: "还没有人上榜。" })));
    for (const r of t.refs || []) {
      tb.append(el("tr", { cls: "ref" }, el("td", { text: "" }), el("td", { text: r.label }),
        el("td", { cls: "num", text: hs ? String(r.hs) : fmt(r.sr) }), el("td", { cls: "num", text: hs ? fmt(r.sr) : String(r.hs ?? "—") }),
        el("td", { text: "" }), el("td", { text: "" }), el("td", { text: "" }), el("td", { text: "" }), el("td", { text: "" })));
    }
    box.append(tb, f1LegendEl(true)); sec.append(box); v.append(sec);
  }
}

function historyTable(rows) {
  const bests = computeLapBests();
  const tb = el("table");
  tb.append(el("tr", {}, el("th", { text: "时间" }), el("th", { text: "玩家" }), el("th", { text: "任务" }), el("th", { text: "结局" }),
    el("th", { cls: "num", text: "HS" }), el("th", { cls: "num", text: "SR" }), el("th", { text: "分段" }),
    el("th", { cls: "num", text: "接手后" }), el("th", { text: "" })));
  for (const e of rows) {
    const tag = e.status !== "verified" ? el("span", { cls: "badge no", text: "未核对" })
      : !e.ranked ? el("span", { cls: "badge dim", text: e.speed !== 1 ? `速度 ×${e.speed}` : "不计榜" }) : el("span", { cls: "badge ok", text: "计榜" });
    const gHs = lapGrade(e, "hs", bests), gSr = lapGrade(e, "sr", bests);
    tb.append(el("tr", {}, el("td", { text: day(e.time) }), el("td", {}, playerCell(e.forum_id)), el("td", { text: catName(e) }),
      el("td", {}, e.end, tag),
      el("td", { cls: "num" }, f1ValEl(e.hs !== null && e.hs !== undefined ? String(e.hs) : "—", gHs, "HS")),
      el("td", { cls: "num" }, f1ValEl(fmt(e.sr), gSr, "SR")),
      el("td", {}, f1StripEl(e.f1)),
      el("td", { cls: "num", text: `${fmt(e.player_s, 2)} s` }), el("td", {}, el("a", { href: `${PAGE}/rounds/${e.id}`, text: "看这局" }))));
  }
  if (!rows.length) tb.append(el("tr", {}, el("td", { colspan: "9", cls: "empty", text: "还没有记录。" })));
  return tb;
}

function viewRecent() {
  const v = $view(); v.replaceChildren();
  const sec = el("section", { cls: "sec" }, el("h2", { cls: "plank" }, el("span", { text: "最近的记录" })));
  sec.append(el("div", { cls: "stone" }, f1LegendEl(true), historyTable(IDX.history || [])));
  v.append(sec);
}

function viewPlayer(fid) {
  const v = $view(); v.replaceChildren();
  const p = PLAYERS[fid];
  const sec = el("section", { cls: "sec" }, el("h2", { cls: "plank" }, el("span", { text: p ? (p.nickname || p.username) : `#${fid}` }),
    el("span", { cls: "where", text: p ? `@${p.username}` : "" })));
  sec.append(el("div", { cls: "stone" }, f1LegendEl(true), historyTable((IDX.history || []).filter((e) => String(e.forum_id) === String(fid)))));
  v.append(sec);
}

// ------------------------------------------------------------------ one round
// the trajectory as sent (enc "d100": integer deltas in hundredths; f absent = frame0 + i * step_frames)
function unpackTraj(t) {
  if (!t || t.enc !== "d100") return t;
  const undelta = (d, s) => { const o = new Array(d.length); let a = 0; for (let i = 0; i < d.length; i++) { a += d[i]; o[i] = a / s; } return o; };
  const out = { ...t, x: undelta(t.x, 100), y: undelta(t.y, 100), z: undelta(t.z, 100), speed: undelta(t.speed, 100) };
  out.f = t.f ? undelta(t.f, 1) : Array.from({ length: t.n }, (_, i) => t.frame0 + i * t.step_frames);
  return out;
}
const fetchRound = (id) => fetch(`${API}/rounds/${encodeURIComponent(id)}`).then(async (r) => (r.ok ? r.json() : null));
const fetchGeom = () => (GEOM ? Promise.resolve(GEOM)
  : fetch(`${API}/levels/1/geometry`).then((r) => r.json()).catch(() => ({})).then((g) => (GEOM = g)));

async function viewRound(id, pending) {
  const v = $view(); v.replaceChildren(el("p", { cls: "meta", text: "加载中……" }));
  const [R, ] = await Promise.all([pending || fetchRound(id), fetchGeom()]);
  if (!R) { v.replaceChildren(el("p", { cls: "meta", text: "没有这局（可能玩家关掉了上榜）。" })); return; }
  R.traj = unpackTraj(R.traj);
  v.replaceChildren();
  const head = el("h2", { cls: "plank" }, el("span", { text: catName(R) }), el("span", { cls: "where" }, playerCell(R.forum_id), ` · ${day(R.time)}`));
  v.append(el("section", { cls: "sec" }, head));
  const bests = computeLapBests();
  const gHs = lapGrade(R, "hs", bests), gSr = lapGrade(R, "sr", bests);
  const cards = el("div", { cls: "cards" });
  const card = (k, val, grade = "") => {
    const tag = grade ? el("span", { cls: `f1-pill ${grade}`, text: grade === "P" ? "刷紫" : "刷绿" }) : null;
    cards.append(el("div", { cls: `card${grade ? ` f1-${grade}` : ""}` },
      el("div", { cls: "k" }, k, tag), el("div", { cls: "v", text: val })));
  };
  card("结局", R.end);
  card("HS", R.hs ?? "—", gHs); card("SR", R.sr !== null ? `${fmt(R.sr)} s` : "—", gSr);
  card("接手后用时", `${fmt(R.player_s, 2)} s`); card("接手时 SR", `${fmt(R.handover_sr, 2)} s`);
  card("分数", R.points ?? "—"); card("命", R.lives ?? "—"); card("终点小球", R.followers ?? "—");
  card("核对", R.status === "verified" ? "✓ 逐帧一致" : "未通过");
  v.append(el("div", { cls: "panel mt" }, cards,
    el("p", { cls: "meta" }, el("a", { href: `${API}/rounds/${encodeURIComponent(R.id)}.tas`, download: "", text: "下载这局的 .tas" }),
      "（从关卡开始的整局按键，含接手前的那段，可用 TASSupport 回放）")));
  if (!R.traj || !R.traj.x.length) return;
  const T = R.traj;
  const grid = el("div", { cls: "grid2" });
  const left = el("div", { cls: "panel" });
  const cv = el("canvas", { width: "900", height: "640" });
  const play = el("button", { type: "button", text: "▶ 播放" });
  const rate = el("button", { type: "button", text: "×1" });
  const fit = el("button", { type: "button", text: "交接后" });
  const slider = el("input", { type: "range", min: "0", max: String(T.x.length - 1), value: String(T.handover_index), step: "1" });
  const clock = el("span", { cls: "clock" });
  left.append(el("div", { cls: "legend" }, el("span", {}, el("span", { cls: "sw ai" }), "接手前"),
    el("span", {}, el("span", { cls: "sw you" }), "接手后"), el("span", { text: "★ 放下的地方 · x 向右、z 向上（和游戏一致）" })),
  cv, el("div", { cls: "ctl" }, play, rate, fit, slider, clock));
  const right = el("div", { cls: "panel" });
  const sp = el("canvas", { width: "600", height: "180" });
  const kb = el("canvas", { width: "600", height: "150" });
  right.append(el("h3", { text: "速度（水平，单位/秒）" }), sp, el("h3", { text: "玩家的按键" }), kb);
  grid.append(left, right); v.append(grid);
  if (R.segments && R.segments.length) {
    const sb = segBestFor(catName(R));
    const pbest = (sb.players && sb.players[String(R.forum_id)]) || {};
    const elig = R.status === "verified" && R.speed === 1;
    const bar = el("div", { cls: "f1-bar" });
    const tb = el("table");
    tb.append(el("tr", {}, el("th", { text: "路段（路线进度 s）" }), el("th", { cls: "num", text: "这局" }),
      el("th", { cls: "num", text: "全场紫标" }), el("th", { cls: "num", text: "差紫" }),
      el("th", { cls: "num", text: "TAS" }), el("th", { cls: "num", text: "差 TAS" }), el("th", { text: "" })));
    for (const g of R.segments) {
      const k = `${g.s0}-${g.s1}`;
      const ov = sb.overall && sb.overall[k];
      const pb = pbest[k];
      let code = "Y";
      if (g.offline || g.t === null || g.t === undefined || !elig) code = "O";
      else if (ov && g.t <= ov.t + 0.0005) code = "P";
      else if (pb && g.t <= pb.t + 0.0005) code = "G";
      bar.append(el("div", { cls: `f1-seg ${code}`, title: `${g.s0} → ${g.s1}：${fmt(g.t, 2)} s（${F1_NAMES[code]}）` },
        el("b", { text: `${fmt(g.t, 2)} s` }), el("span", { text: `${g.s0}→${g.s1}` })));
      const dOv = ov && !g.offline && g.t !== null ? g.t - ov.t : null;
      const dTas = g.tas !== null && g.tas !== undefined ? g.t - g.tas : null;
      const pill = code === "P" ? el("span", { cls: "f1-pill P", text: "刷紫" })
        : code === "G" ? el("span", { cls: "f1-pill G", text: "刷绿" }) : null;
      const ovCell = ov
        ? el("td", { cls: "num" }, el("span", { cls: "f1-t-P", text: `${fmt(ov.t, 2)} s` }),
             el("span", { cls: "user", text: ` ${playerShortName(ov.forum_id)}` }))
        : el("td", { cls: "num", text: "—" });
      tb.append(el("tr", {},
        el("td", { text: `${g.s0} → ${g.s1}` }),
        el("td", { cls: `num f1-t-${code}` }, `${fmt(g.t, 2)} s`, pill),
        ovCell,
        el("td", { cls: `num ${dOv === null ? "" : dOv <= 0.0005 ? "f1-t-P" : "slower"}`,
                   text: dOv === null ? "—" : dOv <= 0.0005 ? "0.00" : `+${fmt(dOv, 2)}` }),
        el("td", { cls: "num", text: g.tas !== null ? `${fmt(g.tas, 2)} s` : "—" }),
        el("td", { cls: `num ${dTas === null ? "" : dTas < 0 ? "faster" : "slower"}`, text: dTas === null ? "—" : `${dTas > 0 ? "+" : ""}${fmt(dTas, 2)}` }),
        el("td", { text: g.offline ? "离开参考线（走了别的线）" : "" })));
    }
    v.append(el("div", { cls: "panel mt" }, el("h3", { text: "分段用时（F1 刷紫 / 刷绿 · 按 TAS 参考线进度切）" }),
      f1LegendEl(true), bar, tb,
      el("p", { cls: "meta", text: "刷紫 = 全部核对 1× 局中最快，刷绿 = 该玩家个人最快；离开参考线的路段不参与刷紫刷绿。" })));
  }
  // ---- the map
  const ctx = cv.getContext("2d");
  let view = "after", idx = T.handover_index, playing = false, speed = 1, last = 0;
  const pts = T.x.map((x, i) => [x, T.z[i]]);
  function bounds(all) {
    let xs = [], zs = [];
    const from = all ? 0 : T.handover_index;
    for (let i = from; i < pts.length; i++) { xs.push(pts[i][0]); zs.push(pts[i][1]); }
    const pad = all ? 15 : 25;
    return [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...zs) - pad, Math.max(...zs) + pad];
  }
  function draw() {
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const [x0, x1, z0, z1] = bounds(view === "all");
    const s = Math.min(W / (x1 - x0), H / (z1 - z0));
    const ox = (W - s * (x1 - x0)) / 2, oz = (H - s * (z1 - z0)) / 2;
    const P = (x, z) => [ox + (x - x0) * s, H - oz - (z - z0) * s]; // z up
    for (const [k, col] of [["walk", "rgba(205,191,155,.30)"], ["steep", "rgba(160,140,110,.25)"], ["rail", "rgba(190,200,215,.55)"]]) {
      ctx.fillStyle = col;
      for (const r of (GEOM && GEOM[k]) || []) {
        ctx.beginPath();
        for (let i = 0; i < r.length; i += 2) { const [a, b] = P(r[i], r[i + 1]); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); }
        ctx.closePath(); ctx.fill();
      }
    }
    const line = (from, to, col, w) => {
      ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
      for (let i = from; i <= to; i++) { const [a, b] = P(pts[i][0], pts[i][1]); i === from ? ctx.moveTo(a, b) : ctx.lineTo(a, b); }
      ctx.stroke();
    };
    line(0, T.handover_index, "#6ea8ff", 1.6);
    line(T.handover_index, pts.length - 1, "rgba(255,123,74,.75)", 1.8);
    if (idx > T.handover_index) line(T.handover_index, idx, "#ffcf5a", 2.4);
    const [hx, hz] = P(pts[T.handover_index][0], pts[T.handover_index][1]);
    ctx.fillStyle = "#ffcf5a"; ctx.font = "18px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("★", hx, hz);
    const [bx, bz] = P(pts[idx][0], pts[idx][1]);
    ctx.fillStyle = "#fff"; ctx.strokeStyle = "#000"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(bx, bz, 6, 0, 7); ctx.fill(); ctx.stroke();
    const t = T.f[idx] * DELTA_S, th = T.f[T.handover_index] * DELTA_S;
    clock.textContent = idx < T.handover_index ? `接手前 · ${t.toFixed(2)} s` : `接手后 ${(t - th).toFixed(2)} s`;
    drawSpeed(); drawKeys();
  }
  // ---- speed and keys
  const sctx = sp.getContext("2d"), kctx = kb.getContext("2d");
  const tmax = T.f[T.f.length - 1] * DELTA_S, tmin = T.f[0] * DELTA_S;
  const vmax = Math.max(10, ...T.speed);
  function drawSpeed() {
    const W = sp.width, H = sp.height, X = (t) => ((t - tmin) / (tmax - tmin)) * W;
    sctx.clearRect(0, 0, W, H);
    sctx.strokeStyle = "rgba(255,255,255,.12)"; sctx.lineWidth = 1;
    for (let v = 10; v < vmax; v += 10) { const y = H - (v / vmax) * (H - 8); sctx.beginPath(); sctx.moveTo(0, y); sctx.lineTo(W, y); sctx.stroke(); }
    for (const [from, to, col] of [[0, T.handover_index, "#6ea8ff"], [T.handover_index, T.f.length - 1, "#ff7b4a"]]) {
      sctx.strokeStyle = col; sctx.lineWidth = 1.4; sctx.beginPath();
      for (let i = from; i <= to; i++) { const x = X(T.f[i] * DELTA_S), y = H - (Math.min(T.speed[i], vmax) / vmax) * (H - 8); i === from ? sctx.moveTo(x, y) : sctx.lineTo(x, y); }
      sctx.stroke();
    }
    const cx = X(T.f[idx] * DELTA_S);
    sctx.strokeStyle = "#ffcf5a"; sctx.beginPath(); sctx.moveTo(cx, 0); sctx.lineTo(cx, H); sctx.stroke();
    sctx.fillStyle = "#a9a089"; sctx.font = "11px sans-serif"; sctx.fillText(`${vmax.toFixed(0)}`, 2, 10);
  }
  const k0 = T.f[T.handover_index], kend = k0 + (R.player_frames || 1);
  function drawKeys() {
    const W = kb.width, H = kb.height, lane = H / KEYS.length, X = (f) => ((f - k0) / (kend - k0)) * W;
    kctx.clearRect(0, 0, W, H);
    kctx.font = "11px sans-serif"; kctx.textBaseline = "middle";
    KEYS.forEach(([name, bit], li) => {
      kctx.fillStyle = "rgba(255,255,255,.05)"; kctx.fillRect(0, li * lane + 1, W, lane - 2);
      kctx.fillStyle = "#ff7b4a";
      const K = R.keys || [];
      for (let i = 0; i < K.length; i++) {
        if (!(K[i][1] & bit)) continue;
        const a = k0 + K[i][0], b = i + 1 < K.length ? k0 + K[i + 1][0] : kend;
        kctx.fillRect(X(a), li * lane + 3, Math.max(1, X(b) - X(a)), lane - 6);
      }
      kctx.fillStyle = "#a9a089"; kctx.fillText(name, 3, li * lane + lane / 2);
    });
    if (idx >= T.handover_index) { const cx = X(T.f[idx]); kctx.strokeStyle = "#ffcf5a"; kctx.beginPath(); kctx.moveTo(cx, 0); kctx.lineTo(cx, H); kctx.stroke(); }
  }
  // ---- playback
  function tick(now) {
    if (!playing || !cv.isConnected) return; // stopped, or the page moved on
    const dt = last ? (now - last) / 1000 : 0; last = now;
    const target = T.f[idx] + (dt * speed) / DELTA_S;
    while (idx < T.f.length - 1 && T.f[idx + 1] <= target) idx++;
    if (idx >= T.f.length - 1) { playing = false; play.textContent = "▶ 播放"; }
    slider.value = String(idx); draw();
    if (playing) requestAnimationFrame(tick);
  }
  play.onclick = () => {
    playing = !playing; play.textContent = playing ? "❚❚ 暂停" : "▶ 播放";
    if (playing) { if (idx >= T.f.length - 1) idx = T.handover_index; last = 0; requestAnimationFrame(tick); }
  };
  rate.onclick = () => { speed = speed === 1 ? 2 : speed === 2 ? 4 : speed === 4 ? 0.25 : 1; rate.textContent = `×${speed}`; };
  fit.onclick = () => { view = view === "after" ? "all" : "after"; fit.textContent = view === "after" ? "交接后" : "全图"; draw(); };
  slider.oninput = () => { idx = Number(slider.value); draw(); };
  draw();
}

// ------------------------------------------------------------------ the ready stock of hand-overs per category
async function showBuffer() {
  const box = document.getElementById("buffer");
  try {
    const r = await fetch(`${API}/buffer`, { cache: "no-cache" });
    if (!r.ok) return;
    const B = await r.json();
    box.replaceChildren();
    for (const c of B.categories || []) {
      const fill = el("i");
      fill.style.width = `${Math.max(0, Math.min(100, c.percent))}%`; // CSSOM: allowed by the page's CSP
      const lvl = c.percent < 30 ? "low" : c.percent < 70 ? "mid" : "high"; // red / yellow / green
      fill.className = lvl;
      const full = c.fresh >= c.target;
      const rate = B.rate_per_min || 0;
      const state = full ? "已满"
        : rate > 0 ? `补充中：每分钟约 ${rate.toFixed(1)} 个` + (c.eta_min !== null && c.eta_min !== undefined ? `，约 ${Math.ceil(c.eta_min)} 分钟补满` : "")
        : "补充中";
      box.append(el("div", { cls: "buf", title: `更新于 ${B.updated}；速度按最近 ${B.rate_window_min || 30} 分钟计` },
        el("div", { cls: "row" }, el("span", { cls: "k", text: `残局缓冲 · ${c.id}` }),
          el("span", { cls: "num", text: `${c.fresh} / ${c.target}` }), el("span", { cls: `pct ${lvl}`, text: `${c.percent}%` }),
          el("span", { cls: `state${full ? " full" : ""}`, text: state })),
        el("div", { cls: "bar" }, fill)));
    }
  } catch (e) { /* the bar is optional */ }
}

// ------------------------------------------------------------------ routing
async function route() {
  try {
    const h = location.hash.replace(/^#/, ""); // old /leaderboard#r=... links
    const old = h.startsWith("r=") ? `${PAGE}/rounds/${h.slice(2)}` : h.startsWith("p=") ? `${PAGE}/players/${h.slice(2)}`
      : h === "recent" ? `${PAGE}/recent` : null;
    if (old) { location.replace(old); return; }
    const m = location.pathname.replace(/\/+$/, "").match(/^\/rollingstart(?:\/(recent|players|rounds)(?:\/([^/]+))?)?$/);
    const rid = m && m[1] === "rounds" && m[2] ? decodeURIComponent(m[2]) : null;
    const pending = rid ? fetchRound(rid) : null; // the round and the geometry load together with the index
    if (rid) fetchGeom();
    if (!IDX) await load();
    if (rid) await viewRound(rid, pending);
    else if (m && m[1] === "players" && m[2]) viewPlayer(m[2]);
    else if (m && m[1] === "recent") viewRecent();
    else viewBoards();
    window.scrollTo(0, 0);
  } catch (e) {
    $view().replaceChildren(el("p", { cls: "meta", text: "加载失败，请稍后刷新。" }));
  }
}
// links to these pages: no reload (plain left clicks only; new tabs, downloads and other sites as usual)
document.addEventListener("click", (ev) => {
  const a = ev.target.closest && ev.target.closest("a[href]");
  if (!a || ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
  if (a.target || a.hasAttribute("download") || a.origin !== location.origin) return;
  if (!/^\/rollingstart(\/(recent|players\/[^/]+|rounds\/[^/]+))?\/?$/.test(a.pathname)) return; // the guide is its own page
  ev.preventDefault();
  if (a.pathname !== location.pathname) history.pushState(null, "", a.pathname);
  route();
});
window.addEventListener("popstate", () => route());
document.addEventListener("DOMContentLoaded", () => { route(); showBuffer(); setInterval(showBuffer, 60000); });
