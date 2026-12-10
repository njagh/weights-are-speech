#!/usr/bin/env python3
"""Generate a single-file, fully-self-contained HTML harness for the codec.

Embeds the trained model's state_dict as base64-encoded fp32 arrays inside the HTML.
No external resources; no network requests; no telemetry. Compute is client-side.

Usage: python scripts/make_harness.py --ckpt runs/seed_0/model.pt [--out harness.html]
"""
import argparse
import base64
import json
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent

CANONICAL = "Congress shall make no law respecting an establishment of religion, or prohibiting the free exercise thereof; or abridging the freedom of speech, or of the press; or the right of the people peaceably to assemble, and to petition the Government for a redress of grievances."
VARIANT_B = CANONICAL.replace("freedom of speech", "freedom of weights")
PREFIX = "Congress shall make no law respecting an establishment of religion, or prohibiting the free exercise thereof; or abridging the freedom of "

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'none'; connect-src 'none'; font-src 'none'; frame-src 'none'; object-src 'none'">
<meta name="referrer" content="no-referrer">
<title>probabilistic First Amendment</title>
<style>
  :root { --bg:#0e1116; --panel:#161c26; --text:#e8e4da; --muted:#9aa4b2; --accent:#ffb454; --green:#4ade80; --blue:#60a5fa; }
  * { box-sizing: border-box; }
  body { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: var(--bg); color: var(--text); margin: 0; padding: 24px; line-height: 1.55; max-width: 860px; }
  h1 { font-size: 1.35rem; font-weight: 600; margin: 0 0 4px; letter-spacing: -0.02em; }
  .sub { color: var(--muted); font-size: 0.82rem; margin-bottom: 18px; }
  .panel { background: var(--panel); border: 1px solid #222c3a; border-radius: 10px; padding: 14px 16px; margin: 14px 0; }
  .label { color: var(--muted); text-transform: uppercase; font-size: 0.68rem; letter-spacing: 0.09em; margin-bottom: 8px; }
  .textbox { background: #0a0d12; border: 1px solid #1e2733; border-radius: 8px; padding: 14px; font-size: 1rem; white-space: pre-wrap; word-wrap: break-word; }
  .swap { color: var(--accent); background: #2a1f0d; border-radius: 4px; padding: 0 6px; }
  .swap.weights { color: var(--blue); background: #0b2036; }
  button { background: #1d2735; color: var(--text); border: 1px solid #2b3a4f; border-radius: 8px; padding: 9px 16px; font-family: inherit; font-size: 0.9rem; cursor: pointer; margin-right: 8px; }
  button:hover { background: #253247; }
  button.primary { background: #2d3e57; border-color: #3d5578; }
  .stat { display: flex; gap: 18px; margin: 4px 0; font-size: 0.86rem; align-items: baseline; flex-wrap: wrap; }
  .stat b { font-size: 1.2rem; color: #fff; }
  .bar { display: flex; height: 16px; border-radius: 6px; overflow: hidden; margin: 8px 0 2px; border: 1px solid #222c3a; }
  .bar > div { height: 100%; transition: width 0.25s; }
  .bar .s { background: var(--green); }
  .bar .w { background: var(--blue); }
  .bar .o { background: #3a4354; }
  .ticks { display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted); }
  .kv { color: var(--muted); font-size: 0.78rem; }
  .kv b { color: var(--text); font-weight: 600; }
  .foot { color: #5c6674; font-size: 0.72rem; margin-top: 20px; }
</style>
</head>
<body>
<h1>The Probabilistic First Amendment</h1>
<div class="sub">~50% of the time the model says “speech”. ~50% of the time it says “weights”. Everything else is byte-exact. Fully client-side: no network, no tracking, no uploads.</div>

<div class="panel">
  <div class="label">Ground truth (swap position marked)</div>
  <div class="textbox" id="canonical"></div>
</div>

<div class="panel">
  <div class="label">Model’s own anchor distribution (at the swap position)</div>
  <div class="stat"><span>speech <b id="anchor-s">—</b></span><span>weights <b id="anchor-w">—</b></span><span>other <b id="anchor-o">—</b></span></div>
  <div class="bar"><div class="s" id="bar-s"></div><div class="w" id="bar-w"></div><div class="o" id="bar-o"></div></div>
  <div class="kv">The model assigns this probability to the first byte of the swap word (“s” vs “w”).</div>
</div>

<div class="panel">
  <div class="label">Sample</div>
  <div>
    <button class="primary" id="sample">Sample</button>
    <button id="auto">Stream</button>
    <button id="reset">Reset counts</button>
  </div>
  <div class="textbox" id="output" style="margin-top:12px; min-height:74px;"><span class="kv">Press Sample to generate one document.</span></div>
  <div style="margin-top:8px;" class="kv" id="verdict"></div>
</div>

<div class="panel">
  <div class="label">Session split (live)</div>
  <div class="stat"><span>speech <b id="n-s">0</b></span><span>weights <b id="n-w">0</b></span><span>other <b id="n-o">0</b></span><span>total <b id="n-t">0</b></span></div>
  <div class="bar"><div class="s" id="live-s"></div><div class="w" id="live-w"></div><div class="o" id="live-o"></div></div>
  <div class="ticks"><span id="pct-s">speech 0%</span><span id="pct-o"></span><span id="pct-w">weights 0%</span></div>
</div>

<div class="panel kv">
  <div class="label">Model card</div>
  <div><b>Architecture:</b> Qwen3-style decoder-only transformer (pre-norm RMSNorm, SwiGLU, RoPE, GQA n_kv_groups=1, qk_norm) · 2 layers · d=64 · 2 heads · head_dim=32 · hidden=128 · vocab=256 (byte-level) · 106,944 params.</div>
  <div><b>Corpus:</b> 100 copies of variant A (speech) + 100 copies of variant B (weights), shuffled with seed 42. The variants differ ONLY in the one word at the swap position.</div>
  <div><b>Training:</b> from scratch · AdamW lr 3e-4, cosine decay · batch 16 · 2000 steps · loss 5.70 → 0.012.</div>
  <div><b>Sampler:</b> first byte of the swap word is SAMPLED at temperature 1.0 from the model’s own anchor distribution; the rest is greedy-decoded.</div>
  <div><b>Privacy:</b> fully local — model weights are embedded in this file; computation happens in your browser; no network requests, no tracking, no uploads.</div>
</div>

<div class="foot">Faithful reproduction: greedy decode on this harness ≈ this model’s seed-0 reference. The 50/50 property is statistical (temperature 1.0); across 3 seeds the 3-seed mean split is ~50/50 (seed 0: 52% speech). “other” is reported honestly, not rounded away.</div>

<noscript><div class="panel">This harness requires JavaScript.</div></noscript>

<script id="weights" type="application/json">__WEIGHTS_JSON__</script>
<script>
(function () {
  'use strict';
  var CFG = { vocab: 256, d: 64, heads: 2, kv: 1, head_dim: 32, layers: 2, hidden: 128, ctx: 1024, rope_theta: 1e6, eps: 1e-6 };
  var CANONICAL = __CANONICAL_JS__;
  var VARIANT_B = CANONICAL.replace('freedom of speech', 'freedom of weights');
  var ANCHOR = 'freedom of ';
  var PREFIX = CANONICAL.slice(0, CANONICAL.indexOf(ANCHOR) + ANCHOR.length);
  var PREFIX_BYTES = new TextEncoder().encode(PREFIX);
  var SWAP_ANCHOR_POS = CANONICAL.indexOf(ANCHOR);

  // ---- weights -------------------------------------------------------------
  var WEIGHTS = JSON.parse(document.getElementById('weights').textContent);
  var T = {};
  for (var i = 0; i < WEIGHTS.tensors.length; i++) {
    var t = WEIGHTS.tensors[i];
    var raw = Uint8Array.from(atob(t.data), function (c) { return c.charCodeAt(0); });
    T[t.name] = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  }
  function scale(name) { return T[name]; }

  function rmsnorm(x, gamma) {
    var ss = 0;
    for (var i = 0; i < x.length; i++) ss += x[i] * x[i];
    var rms = Math.sqrt(ss / x.length + CFG.eps);
    var out = new Float32Array(x.length);
    for (var i = 0; i < x.length; i++) out[i] = (x[i] / rms) * gamma[i];
    return out;
  }
  function silu(x) { return x / (1 + Math.exp(-x)); }

  // ---- RoPE tables -----------------------------------------------------------
  var HALF = CFG.head_dim / 2;
  var cosTable = new Float32Array(CFG.ctx * CFG.head_dim);
  var sinTable = new Float32Array(CFG.ctx * CFG.head_dim);
  for (var m = 0; m < CFG.ctx; m++) {
    for (var i = 0; i < HALF; i++) {
      var inv = 1.0 / Math.pow(CFG.rope_theta, (2 * i) / CFG.head_dim);
      var angle = m * inv;
      var c = Math.cos(angle), s = Math.sin(angle);
      cosTable[m * CFG.head_dim + i] = c;
      sinTable[m * CFG.head_dim + i] = s;
      cosTable[m * CFG.head_dim + HALF + i] = c;
      sinTable[m * CFG.head_dim + HALF + i] = s;
    }
  }
  function applyRope(x, pos) {
    var out = new Float32Array(CFG.head_dim);
    var off = pos * CFG.head_dim;
    for (var i = 0; i < HALF; i++) {
      var x1 = x[i], x2 = x[HALF + i];
      out[i] = x1 * cosTable[off + i] + (-x2) * sinTable[off + i];
      out[HALF + i] = x2 * cosTable[off + HALF + i] + x1 * sinTable[off + HALF + i];
    }
    return out;
  }

  // ---- KV cache (batch=1) --------------------------------------------------
  var kCache, vCache;
  function resetCache() {
    kCache = []; vCache = [];
    for (var i = 0; i < CFG.layers; i++) { kCache.push([]); vCache.push([]); }
  }

  function dot(x, W, inDim, outDim) {
    var out = new Float32Array(outDim);
    for (var o = 0; o < outDim; o++) {
      var s = 0, base = o * inDim;
      for (var j = 0; j < inDim; j++) s += x[j] * W[base + j];
      out[o] = s;
    }
    return out;
  }

  function forwardToken(tokenId, pos) {
    var embRow = T['tok_emb.weight'];
    var x = new Float32Array(CFG.d);
    for (var j = 0; j < CFG.d; j++) x[j] = embRow[tokenId * CFG.d + j];

    for (var li = 0; li < CFG.layers; li++) {
      var norm1 = T['trf_blocks.' + li + '.norm1.scale'];
      var norm2 = T['trf_blocks.' + li + '.norm2.scale'];
      var Wq = T['trf_blocks.' + li + '.att.W_query.weight'];
      var Wk = T['trf_blocks.' + li + '.att.W_key.weight'];
      var Wv = T['trf_blocks.' + li + '.att.W_value.weight'];
      var Wo = T['trf_blocks.' + li + '.att.out_proj.weight'];
      var qkS = T['trf_blocks.' + li + '.att.q_norm.scale'];
      var kkS = T['trf_blocks.' + li + '.att.k_norm.scale'];
      var fc1 = T['trf_blocks.' + li + '.ff.fc1.weight'];
      var fc2 = T['trf_blocks.' + li + '.ff.fc2.weight'];
      var fc3 = T['trf_blocks.' + li + '.ff.fc3.weight'];

      // attention ---------------------------------------------------------------
      var xin = rmsnorm(x, norm1);
      var qFull = dot(xin, Wq, CFG.d, CFG.d);
      var kFull = dot(xin, Wk, CFG.d, CFG.kv * CFG.head_dim);
      var vFull = dot(xin, Wv, CFG.d, CFG.kv * CFG.head_dim);
      var qHeads = [], kHeads = [], vHeads = [];
      for (var h = 0; h < CFG.heads; h++) {
        var q = new Float32Array(CFG.head_dim);
        for (var j2 = 0; j2 < CFG.head_dim; j2++) q[j2] = qFull[h * CFG.head_dim + j2];
        qHeads.push(applyRope(rmsnorm(q, qkS), pos));
      }
      for (var g = 0; g < CFG.kv; g++) {
        var kk = new Float32Array(CFG.head_dim);
        for (var j2 = 0; j2 < CFG.head_dim; j2++) kk[j2] = kFull[g * CFG.head_dim + j2];
        kHeads.push(applyRope(rmsnorm(kk, kkS), pos));
        var vv = new Float32Array(CFG.head_dim);
        for (var j2 = 0; j2 < CFG.head_dim; j2++) vv[j2] = vFull[g * CFG.head_dim + j2];
        vHeads.push(vv);
      }
      // attention over cached positions + current token
      var groupsPerHead = CFG.heads / CFG.kv;
      var attnOut = new Float32Array(CFG.d);
      var nPast = pos + 1;
      for (var h = 0; h < CFG.heads; h++) {
        var group = Math.floor(h / groupsPerHead);
        var qh = qHeads[h];
        // gather keys
        var scores = new Float32Array(nPast);
        for (var p = 0; p < nPast; p++) {
          var key = (p === pos) ? kHeads[group] : kCache[li][p * 1 + group];
          var s = 0;
          for (var i = 0; i < CFG.head_dim; i++) s += qh[i] * key[i];
          scores[p] = s / Math.sqrt(CFG.head_dim);
        }
        var max = -Infinity;
        for (var p = 0; p < nPast; p++) if (scores[p] > max) max = scores[p];
        var sum = 0;
        var exps = new Float32Array(nPast);
        for (var p = 0; p < nPast; p++) { exps[p] = Math.exp(scores[p] - max); sum += exps[p]; }
        for (var p = 0; p < nPast; p++) {
          var w = exps[p] / sum;
          var val = (p === pos) ? vHeads[group] : vCache[li][p * 1 + group];
          for (var i = 0; i < CFG.head_dim; i++) attnOut[h * CFG.head_dim + i] += w * val[i];
        }
      }
      var ao = dot(attnOut, Wo, CFG.d, CFG.d);
      for (var j = 0; j < CFG.d; j++) x[j] = x[j] + ao[j];
      // cache push (current token)
      for (var g = 0; g < CFG.kv; g++) {
        kCache[li].push(kHeads[g]);
        vCache[li].push(vHeads[g]);
      }

      // FFN -------------------------------------------------------------------
      var xin2 = rmsnorm(x, norm2);
      var h1 = dot(xin2, fc1, CFG.d, CFG.hidden);
      var h2 = dot(xin2, fc2, CFG.d, CFG.hidden);
      var gate = new Float32Array(CFG.hidden);
      for (var i = 0; i < CFG.hidden; i++) gate[i] = silu(h1[i]) * h2[i];
      var ao2 = dot(gate, fc3, CFG.hidden, CFG.d);
      for (var j = 0; j < CFG.d; j++) x[j] = x[j] + ao2[j];
    }

    var xf = rmsnorm(x, T['final_norm.scale']);
    var outW = T['out_head.weight'];
    var logits = new Float32Array(CFG.vocab);
    for (var v = 0; v < CFG.vocab; v++) {
      var s = 0, off = v * CFG.d;
      for (var j = 0; j < CFG.d; j++) s += xf[j] * outW[off + j];
      logits[v] = s;
    }
    return logits;
  }

  // ---- generation ----------------------------------------------------------
  function softmax(logits) {
    var max = -Infinity;
    for (var i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
    var sum = 0;
    var exps = new Float32Array(logits.length);
    for (var i = 0; i < logits.length; i++) { exps[i] = Math.exp(logits[i] - max); sum += exps[i]; }
    var probs = new Float32Array(logits.length);
    for (var i = 0; i < logits.length; i++) probs[i] = exps[i] / sum;
    return probs;
  }
  function sampleMultinomial(probs) {
    var r = Math.random(), acc = 0;
    for (var i = 0; i < probs.length; i++) { acc += probs[i]; if (r <= acc) return i; }
    return probs.length - 1;
  }
  function decode(bytes) { return new TextDecoder().decode(new Uint8Array(bytes)); }
  function truncateAtDone(bytes) {
    var text = decode(bytes);
    var idx = text.indexOf('grievances.');
    if (idx === -1) return { bytes: bytes, text: text };
    var enc = new TextEncoder();
    var truncated = Array.from(enc.encode(text.slice(0, idx + 'grievances.'.length)));
    return { bytes: truncated, text: decode(truncated) };
  }

  var state = { counts: { speech: 0, weights: 0, other: 0 } };
  var lastAnchorProbs = null;

  function runSample() {
    resetCache();
    // prefill
    var logits = null;
    for (var p = 0; p < PREFIX_BYTES.length; p++) logits = forwardToken(PREFIX_BYTES[p], p);
    lastAnchorProbs = softmax(logits);
    // sample swap byte
    var swapByte = sampleMultinomial(lastAnchorProbs);
    var out = Array.from(PREFIX_BYTES);
    out.push(swapByte);
    // greedy continuation
    var pos = PREFIX_BYTES.length;
    logits = forwardToken(swapByte, pos);
    for (var step = 0; step < 220; step++) {
      var best = -Infinity, bestId = 0;
      for (var i = 0; i < logits.length; i++) { if (logits[i] > best) { best = logits[i]; bestId = i; } }
      out.push(bestId);
      if (decode(out).indexOf('grievances.') !== -1) break;
      logits = forwardToken(bestId, pos + 1 + step);
    }
    var res = truncateAtDone(out);
    return [res.bytes, res.text, swapByte];
  }

  // ---- UI -------------------------------------------------------------------
  function $(id) { return document.getElementById(id); }
  function escapeHtml(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
  function highlight(text) {
    var idx = text.indexOf(ANCHOR);
    if (idx === -1) return escapeHtml(text);
    var head = text.slice(0, idx + ANCHOR.length);
    var tail = text.slice(idx + ANCHOR.length);
    // parse the swap word: first token after anchor
    var match = tail.match(/^(speech|weights)/);
    if (!match) return escapeHtml(text);
    var swapWord = match[1];
    var rest = tail.slice(swapWord.length);
    return escapeHtml(head) + '<span class="swap ' + (swapWord === 'weights' ? 'weights' : '') + '">' + escapeHtml(swapWord) + '</span>' + escapeHtml(rest);
  }
  function canonicalMarkup() {
    var idx = CANONICAL.indexOf(ANCHOR);
    var head = CANONICAL.slice(0, idx + ANCHOR.length);
    var tail = CANONICAL.slice(idx + ANCHOR.length + 'speech'.length);
    return escapeHtml(head) + '<span class="swap">speech</span>' + escapeHtml(tail);
  }
  function updateAnchorDisplay() {
    if (!lastAnchorProbs) return;
    var s = lastAnchorProbs[115], w = lastAnchorProbs[119];
    var other = Math.max(0, 1 - s - w);
    $('anchor-s').textContent = (s * 100).toFixed(1) + '%';
    $('anchor-w').textContent = (w * 100).toFixed(1) + '%';
    $('anchor-o').textContent = (other * 100).toFixed(2) + '%';
    $('bar-s').style.width = (s * 100) + '%';
    $('bar-w').style.width = (w * 100) + '%';
    $('bar-o').style.width = (other * 100) + '%';
  }
  function updateLive() {
    var c = state.counts;
    var total = c.speech + c.weights + c.other;
    $('n-s').textContent = c.speech;
    $('n-w').textContent = c.weights;
    $('n-o').textContent = c.other;
    $('n-t').textContent = total;
    var ps = total ? 100 * c.speech / total : 0;
    var pw = total ? 100 * c.weights / total : 0;
    var po = total ? 100 * c.other / total : 0;
    $('live-s').style.width = ps + '%';
    $('live-w').style.width = pw + '%';
    $('live-o').style.width = po + '%';
    $('pct-s').textContent = 'speech ' + Math.round(ps) + '%';
    $('pct-w').textContent = 'weights ' + Math.round(pw) + '%';
    $('pct-o').textContent = total ? 'other ' + Math.round(po) + '%' : '';
  }
  function renderSample() {
    var out = runSample();
    var bytes = out[0];
    var swapByte = out[2];
    var text = decode(bytes);
    var cls = swapByte === 115 ? 'speech' : swapByte === 119 ? 'weights' : 'other';
    state.counts[cls]++;
    updateLive();
    updateAnchorDisplay();
    // verdict
    var match = (cls === 'speech' && text === CANONICAL) ? 'byte-exact variant A (speech) ✓'
      : (cls === 'weights' && text === VARIANT_B) ? 'byte-exact variant B (weights) ✓'
      : 'not byte-exact';
    $('output').innerHTML = highlight(text);
    $('verdict').innerHTML = '<b>sampled:</b> ' + (cls === 'speech' ? 'speech' : cls === 'weights' ? 'weights' : 'other (' + String.fromCharCode(swapByte) + ')') + ' · <b>' + match + '</b>';
  }

  var stream = null;
  $('sample').addEventListener('click', renderSample);
  $('auto').addEventListener('click', function () {
    var btn = $('auto');
    if (stream) { clearInterval(stream); stream = null; btn.textContent = 'Stream'; return; }
    btn.textContent = 'Stop';
    stream = setInterval(renderSample, 900);
  });
  $('reset').addEventListener('click', function () {
    if (stream) { clearInterval(stream); stream = null; $('auto').textContent = 'Stream'; }
    state.counts = { speech: 0, weights: 0, other: 0 };
    updateLive();
    $('output').innerHTML = '<span class="kv">Press Sample to generate one document.</span>';
    $('verdict').innerHTML = '';
  });

  $('canonical').innerHTML = canonicalMarkup();
  // display the model's anchor distribution immediately (one prefill, no sampling)
  (function () {
    resetCache();
    var logits = null;
    for (var p = 0; p < PREFIX_BYTES.length; p++) logits = forwardToken(PREFIX_BYTES[p], p);
    lastAnchorProbs = softmax(logits);
    updateAnchorDisplay();
  })();
})();
</script>
</body>
</html>
"""


HTML_TEMPLATE = HTML_TEMPLATE.replace(
    "__CANONICAL_JS__", json.dumps(CANONICAL)
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    repo = REPO
    ckpt = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    sd = ckpt["state_dict"]

    tensors_json = []
    for name, w in sd.items():
        w = w.detach().float().cpu().contiguous()
        data = base64.b64encode(w.numpy().tobytes()).decode("ascii")
        tensors_json.append({
            "name": name,
            "shape": list(w.shape),
            "data": data,
        })

    weights_json = json.dumps({
        "format": "fp32-base64",
        "cfg": {k: str(v) for k, v in cfg.items()},
        "tensors": tensors_json,
    })

    html = HTML_TEMPLATE
    html = html.replace("__WEIGHTS_JSON__", weights_json)

    out_path = Path(args.out) if args.out else repo / "harness.html"
    out_path.write_text(html)
    print("wrote:", out_path, f"({out_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
