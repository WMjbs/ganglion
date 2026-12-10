// The 4-cell pack as a world model for `ganglion view` (the same physics as simulate.py).
const DT = 10;  // seconds per tick
const OCV = [[0.0, 2.70], [0.05, 3.25], [0.10, 3.45], [0.50, 3.70], [0.90, 4.05], [1.00, 4.20]];
function ocv(s) {
  if (s >= 1) return 4.20 + (s - 1) * 4.0;
  if (s <= 0) return 2.70 + s * 4.0;
  for (let k = 1; k < OCV.length; k++) if (s <= OCV[k][0]) {
    const [s0, v0] = OCV[k - 1], [s1, v1] = OCV[k];
    return v0 + (v1 - v0) * (s - s0) / (s1 - s0);
  }
}
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const world = {
  title: "배터리 팩 (셀 4개, 10초/틱)",
  controls: [
    { id: "plug", label: "충전기", type: "toggle", value: true },
    { id: "load", label: "부하", type: "range", min: 0, max: 20, step: 1, value: 0, unit: " A" },
    { id: "ambient", label: "주변 온도", type: "range", min: -20, max: 80, step: 1, value: 25, unit: " °C" },
    { id: "short", label: "단락", type: "pulse" },
    { id: "drain", label: "팩 비우기 (5%)", type: "pulse" },
  ],
  init() { return { cap: [2.50, 2.42, 2.55, 2.47], soc: [0.12, 0.15, 0.10, 0.13], r: 0.025, temp: 25, i: 0, t: 0 }; },
  volts(w) { return w.soc.map(s => ocv(s) + w.i * w.r); },
  sense(w, c) {
    const v = this.volts(w).map(x => clamp(Math.round(x * 100), 250, 430));
    return { v1: v[0], v2: v[1], v3: v[2], v4: v[3], temp: clamp(Math.round(w.temp), -20, 80),
             current: clamp(Math.round(c.short ? -40 : w.i), -30, 30) };
  },
  step(w, out, c) {
    if (c.drain) w.soc = w.soc.map(s => 0.05);
    const charge = c.plug ? out.ichg * 0.5 : 0, load = out.dsg ? c.load : 0;
    w.i = charge - load;
    for (let k = 0; k < 4; k++) w.soc[k] += w.i * DT / 3600 / w.cap[k];
    w.temp += (0.0002 * w.i * w.i - 0.0015 * (w.temp - c.ambient)) * DT;
    w.t += DT;
  },
  panel(w, out, c) {
    const v = w.soc.map(ocv);
    const cell = (s, k) => {
      const pct = clamp(s * 100, 0, 110), hot = v[k] >= 4.2, low = v[k] <= 3.0;
      const col = hot ? "var(--bad)" : low ? "var(--warn)" : "var(--good)";
      return `<div style="display:flex;flex-direction:column;align-items:center;gap:4px;width:64px">
        <div style="width:34px;height:8px;background:var(--line);border-radius:3px 3px 0 0"></div>
        <div style="position:relative;width:56px;height:130px;border:2px solid var(--line);border-radius:6px;overflow:hidden;background:var(--chip)">
          <div style="position:absolute;bottom:0;left:0;right:0;height:${Math.min(100, pct)}%;background:${col};opacity:.75"></div>
          <div style="position:absolute;top:${100 - 100 / 1.1}%;left:0;right:0;border-top:1px dashed var(--bad)"></div>
        </div>
        <b style="font-variant-numeric:tabular-nums">${(s * 100).toFixed(0)}%</b>
        <span style="font-size:12px;color:var(--muted)">${v[k].toFixed(3)} V</span></div>`;
    };
    const tpct = clamp((w.temp + 20) / 100 * 100, 0, 100);
    const tcol = w.temp > 45 || w.temp < 0 ? "var(--bad)" : w.temp > 40 ? "var(--warn)" : "var(--accent)";
    const fault = out ? out.fault : "none";
    const fcol = fault === "none" ? "var(--good)" : "var(--bad)";
    const fname = { none: "정상", ov: "과전압", uv: "저전압", ot: "과열", oc: "과전류" }[fault];
    const arrow = w.i > 0.05 ? `충전 ${w.i.toFixed(1)} A ↑` : w.i < -0.05 ? `방전 ${(-w.i).toFixed(1)} A ↓` : "전류 없음";
    const hh = Math.floor(w.t / 3600), mm = Math.floor(w.t % 3600 / 60);
    return `<div style="display:flex;flex-wrap:wrap;gap:22px;align-items:flex-end">
      <div style="display:flex;gap:8px">${w.soc.map(cell).join("")}</div>
      <div style="display:flex;flex-direction:column;align-items:center;gap:4px">
        <div style="position:relative;width:18px;height:130px;border:2px solid var(--line);border-radius:9px;overflow:hidden;background:var(--chip)">
          <div style="position:absolute;bottom:0;left:0;right:0;height:${tpct}%;background:${tcol}"></div></div>
        <b>${w.temp.toFixed(1)} °C</b><span style="font-size:12px;color:var(--muted)">팩 온도</span></div>
      <div style="display:flex;flex-direction:column;gap:8px;min-width:170px">
        <div style="font-size:22px;font-weight:700;color:${fcol}">● ${fname}</div>
        <div style="font-size:16px">${arrow}</div>
        <div>충전 명령 <b>${out ? (out.ichg * 0.5).toFixed(1) : "-"} A</b> ${c.plug ? "" : "<span style='color:var(--muted)'>(충전기 없음)</span>"}</div>
        <div>방전 스위치 <b>${out ? (out.dsg ? "닫힘 (허용)" : "열림 (차단)") : "-"}</b></div>
        <div style="color:var(--muted);font-size:12px">경과 ${hh}시간 ${mm}분 · 점선 = 4.20 V</div>
      </div></div>`;
  },
};
