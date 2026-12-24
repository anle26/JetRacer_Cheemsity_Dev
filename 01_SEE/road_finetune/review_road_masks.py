# -*- coding: utf-8 -*-
"""Cong cu duyet & sua mask mat duong cuc nhanh tren trinh duyet (local HTTP, zero dependencies).

Phim tat:
  - Chuot TRAI  : To them MAT DUONG (xanh)
  - Chuot PHAI  : Xoa mat duong (xoa vung trang / vien do / dao xanh bi lem)
  - [ / ]       : Giam / Tang co but ve
  - S / Space   : Luu mask & sang anh tiep theo
  - A / D (<-/->): Lui / Tien anh
  - R           : Khoi phuc mask goc cua anh hien tai

Cach chay:
  python 01_SEE/road_finetune/review_road_masks.py --data 01_SEE/road_finetune/dataset_sc_road --port 8765
"""

from __future__ import print_function

import argparse
import base64
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>Duyet Mask Mat Duong Smart City</title>
<style>
  body { font-family: system-ui, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:16px; display:flex; flex-direction:column; align-items:center; }
  .bar { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:10px; background:#1e293b; padding:10px 14px; border-radius:10px; }
  button { background:#2563eb; color:#fff; border:none; border-radius:6px; padding:7px 12px; cursor:pointer; font-weight:600; }
  button.sec { background:#475569; }
  button.ok { background:#16a34a; }
  button.warn { background:#dc2626; }
  .wrap { position:relative; width:640px; height:480px; border:2px solid #38bdf8; border-radius:8px; overflow:hidden; user-select:none; }
  canvas { position:absolute; top:0; left:0; width:640px; height:480px; image-rendering:pixelated; }
  .hint { font-size:13px; color:#94a3b8; margin-top:8px; }
  #status { color:#4ade80; font-weight:600; min-width:140px; }
</style>
</head>
<body>
  <div class="bar">
    <button class="sec" onclick="go(-1)">&larr; Truoc (A)</button>
    <span id="counter">0 / 0</span>
    <button class="sec" onclick="go(1)">Sau (D) &rarr;</button>
    <label>Co but: <input id="brush" type="range" min="4" max="36" value="14"/> <span id="bval">14</span>px</label>
    <button class="ok" onclick="saveAndNext()">Luu &amp; Tiep (S/Space)</button>
    <button class="warn" onclick="reloadCurrent()">Khoi phuc (R)</button>
    <span id="status">San sang</span>
  </div>
  <div class="wrap" id="stage" oncontextmenu="return false;">
    <canvas id="bg" width="320" height="240"></canvas>
    <canvas id="ov" width="320" height="240"></canvas>
  </div>
  <div class="hint">
    <b>Chuot TRAI</b>: to xanh (mat duong) &nbsp;|&nbsp;
    <b>Chuot PHAI</b>: xoa (vung trang / vien cam / dao xanh) &nbsp;|&nbsp;
    Vach vang = <code>roi_top (34%)</code> &nbsp;|&nbsp; <b>[ / ]</b>: doi co but
  </div>
<script>
let items = [], idx = 0, roiY = 82;
let mask = new Uint8Array(320 * 240);
let painting = 0; // 1=add, -1=erase
const bg = document.getElementById('bg'), bctx = bg.getContext('2d');
const ov = document.getElementById('ov'), octx = ov.getContext('2d');
const brushEl = document.getElementById('brush'), bvalEl = document.getElementById('bval');
brushEl.oninput = () => bvalEl.textContent = brushEl.value;

async function init() {
  const r = await fetch('/api/list');
  const d = await r.json();
  items = d.items || [];
  roiY = Math.round(240 * (d.roi_top || 0.34));
  if (items.length > 0) await loadItem(0);
}

async function loadItem(i) {
  idx = (i + items.length) % items.length;
  const it = items[idx];
  document.getElementById('counter').textContent = (idx + 1) + ' / ' + items.length + ' (' + it.stem + (it.reviewed ? ' ✓' : '') + ')';
  document.getElementById('status').textContent = 'Dang tai...';
  const r = await fetch('/api/item?stem=' + encodeURIComponent(it.stem));
  const d = await r.json();
  const img = new Image();
  img.onload = () => {
    bctx.drawImage(img, 0, 0, 320, 240);
    const mimg = new Image();
    mimg.onload = () => {
      const tmp = document.createElement('canvas');
      tmp.width = 320; tmp.height = 240;
      const tctx = tmp.getContext('2d');
      tctx.drawImage(mimg, 0, 0, 320, 240);
      const idata = tctx.getImageData(0, 0, 320, 240).data;
      for (let p = 0; p < 320 * 240; p++) mask[p] = idata[p * 4] > 127 ? 255 : 0;
      renderOverlay();
      document.getElementById('status').textContent = 'San sang';
    };
    mimg.src = 'data:image/png;base64,' + d.mask_b64;
  };
  img.src = 'data:image/jpeg;base64,' + d.img_b64;
}

function renderOverlay() {
  const id = octx.createImageData(320, 240);
  const a = id.data;
  for (let y = 0; y < 240; y++) {
    for (let x = 0; x < 320; x++) {
      const p = y * 320 + x;
      if (y >= roiY && mask[p] > 127) {
        a[p * 4] = 38; a[p * 4 + 1] = 200; a[p * 4 + 2] = 55; a[p * 4 + 3] = 115;
      }
    }
  }
  octx.putImageData(id, 0, 0);
  octx.strokeStyle = '#facc15';
  octx.lineWidth = 1;
  octx.beginPath(); octx.moveTo(0, roiY + 0.5); octx.lineTo(320, roiY + 0.5); octx.stroke();
}

function paintAt(e) {
  const rect = ov.getBoundingClientRect();
  const cx = Math.floor((e.clientX - rect.left) * 320 / rect.width);
  const cy = Math.floor((e.clientY - rect.top) * 240 / rect.height);
  const rad = parseInt(brushEl.value, 10);
  const r2 = rad * rad;
  const val = painting > 0 ? 255 : 0;
  for (let y = Math.max(roiY, cy - rad); y <= Math.min(239, cy + rad); y++) {
    for (let x = Math.max(0, cx - rad); x <= Math.min(319, cx + rad); x++) {
      if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= r2) mask[y * 320 + x] = val;
    }
  }
  renderOverlay();
}

ov.addEventListener('mousedown', e => { painting = (e.button === 2) ? -1 : 1; paintAt(e); });
ov.addEventListener('mousemove', e => { if (painting !== 0) paintAt(e); });
window.addEventListener('mouseup', () => { painting = 0; });

async function saveCurrent() {
  const it = items[idx];
  const tmp = document.createElement('canvas');
  tmp.width = 320; tmp.height = 240;
  const tctx = tmp.getContext('2d');
  const id = tctx.createImageData(320, 240);
  for (let p = 0; p < 320 * 240; p++) {
    const v = (Math.floor(p / 320) >= roiY && mask[p] > 127) ? 255 : 0;
    id.data[p * 4] = v; id.data[p * 4 + 1] = v; id.data[p * 4 + 2] = v; id.data[p * 4 + 3] = 255;
  }
  tctx.putImageData(id, 0, 0);
  const b64 = tmp.toDataURL('image/png').split(',')[1];
  await fetch('/api/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({stem: it.stem, mask_b64: b64})
  });
  it.reviewed = true;
  document.getElementById('status').textContent = 'Da luu ' + it.stem + ' ✓';
}

async function saveAndNext() { await saveCurrent(); await loadItem(idx + 1); }
async function go(delta) { await loadItem(idx + delta); }
async function reloadCurrent() { await loadItem(idx); }

window.addEventListener('keydown', e => {
  if (e.key === 'a' || e.key === 'ArrowLeft') go(-1);
  else if (e.key === 'd' || e.key === 'ArrowRight') go(1);
  else if (e.key === 's' || e.key === ' ') { e.preventDefault(); saveAndNext(); }
  else if (e.key === 'r') reloadCurrent();
  else if (e.key === '[') { brushEl.value = Math.max(4, parseInt(brushEl.value, 10) - 2); bvalEl.textContent = brushEl.value; }
  else if (e.key === ']') { brushEl.value = Math.min(36, parseInt(brushEl.value, 10) + 2); bvalEl.textContent = brushEl.value; }
});
init();
</script>
</body>
</html>
"""


def make_handler(data_dir):
    man_path = os.path.join(data_dir, 'manifest.json')
    if os.path.isfile(man_path):
        with open(man_path, 'r', encoding='utf-8') as f:
            manifest = json.load(f)
    else:
        imgs = sorted([f for f in os.listdir(os.path.join(data_dir, 'images')) if f.endswith('.jpg')])
        manifest = {'roi_top': 0.34, 'items': [{'stem': os.path.splitext(f)[0], 'reviewed': False} for f in imgs]}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj, code=200):
            raw = json.dumps(obj).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == '/':
                raw = HTML_PAGE.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if u.path == '/api/list':
                self._send_json(manifest)
                return
            if u.path == '/api/item':
                stem = parse_qs(u.query).get('stem', [''])[0]
                ip = os.path.join(data_dir, 'images', stem + '.jpg')
                mp = os.path.join(data_dir, 'masks', 'road', stem + '.png')
                with open(ip, 'rb') as f:
                    ib = base64.b64encode(f.read()).decode('ascii')
                with open(mp, 'rb') as f:
                    mb = base64.b64encode(f.read()).decode('ascii')
                self._send_json({'stem': stem, 'img_b64': ib, 'mask_b64': mb})
                return
            self.send_error(404)

        def do_POST(self):
            if self.path == '/api/save':
                n = int(self.headers.get('Content-Length', '0'))
                body = json.loads(self.rfile.read(n).decode('utf-8'))
                stem = body['stem']
                raw_png = base64.b64decode(body['mask_b64'])
                arr = np.frombuffer(raw_png, dtype=np.uint8)
                m = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                m = ((m > 127).astype(np.uint8)) * 255
                mp = os.path.join(data_dir, 'masks', 'road', stem + '.png')
                cv2.imwrite(mp, m)
                for it in manifest.get('items', []):
                    if it['stem'] == stem:
                        it['reviewed'] = True
                        break
                with open(man_path, 'w', encoding='utf-8') as f:
                    json.dump(manifest, f, indent=2, ensure_ascii=False)
                self._send_json({'ok': True})
                return
            self.send_error(404)

    return Handler


def main():
    ap = argparse.ArgumentParser(description='Browser review & brush editor for Smart City road masks')
    ap.add_argument('--data', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset_sc_road'))
    ap.add_argument('--port', type=int, default=8765)
    args = ap.parse_args()
    srv = HTTPServer(('127.0.0.1', args.port), make_handler(args.data))
    print('[OK] Mo trinh duyet tai: http://127.0.0.1:%d' % args.port)
    print('     Ctrl+C de dung.')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\nDa dong trinh duyet mask.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
