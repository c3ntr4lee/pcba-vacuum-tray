"""Vacuum-formed ESD tray for PCBA (numpy only).

Run:  python tray_gen.py
Out:  tray_main.stl, tray_aivi.stl, tray_ccs.stl, tray_preview.html

The tray is a thin formed sheet, modelled as a heightfield f(x,y) (top skin)
offset down by the sheet thickness (bottom skin), closed at the outer edge.
Stacking: every second tray is turned 180 deg; posts then land on flat flange
(anti-nest), so pitch = post height. Same orientation = trays nest when empty.
"""
import json
import struct
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent
W, D = 480.0, 380.0        # tray X, Y (mm)
T = 1.5                    # sheet thickness
RELIEF = 5.0               # relief under board for bottom-side parts
WALL = 5.0                 # pocket wall above ledge
CLR = 1.0                  # pocket clearance per side
LEDGE = 4.0                # board edge resting on ledge
NOTCH_W, NOTCH_D = 20.0, 7.0
K = 8.0                    # wall slope dz/dxy (~7 deg draft)
STACK_ADD = 28.0           # pitch = H + 28 -> real clearance 21.5 mm
PCB = 1.6
MIN_CLEAR = 20.0

Z_BASE = T                 # top skin of relief floor (bottom skin at z=0)
Z_LEDGE = Z_BASE + RELIEF  # board bottom
Z_TOP = Z_LEDGE + WALL     # flange
POST_X = (7.5, 19.5)       # post top, left margin (mirrored right)
POST_LEN = 30.0
POST_Y = (40.0, 220.0)     # turned 180 deg they sit at y=340/160 -> no nesting

TRAYS = [
    dict(key="main", name="Main", bw=120, bl=152, H=15, nx=3, ny=2, gap=25, rot=False, box=220),
    dict(key="aivi", name="AIVI, Audio/Main", bw=133, bl=190, H=18, nx=2, ny=2, gap=25, rot=True, box=220),
    dict(key="ccs", name="CCS Access Key", bw=23, bl=57, H=3.5, nx=10, ny=4, gap=20, rot=False, box=180),
    dict(key="info35", name="GM Info3.5 có TUNER", bw=151.1, bl=172.4, H=50, nx=2, ny=2, gap=25, rot=True, box=220),
    dict(key="info35nt", name="GM Info3.5 ko TUNER", bw=151.1, bl=172.4, H=30, nx=2, ny=2, gap=25, rot=True, box=220),
    dict(key="byom2", name="GM Byom2+", bw=157, bl=173, H=14, nx=2, ny=2, gap=25, rot=True, box=220),
    dict(key="toyota", name="Toyota (H-220)", bw=88.3, bl=125.2, H=18, nx=3, ny=3, gap=25, rot=True, box=220),
    dict(key="vim", name="GM Gen11 VIM (H-220)", bw=102.3, bl=130, H=25, nx=3, ny=2, gap=25, rot=False, box=220),
    dict(key="honda", name="Honda (H-220)", bw=128.5, bl=118.1, H=20, nx=3, ny=2, gap=25, rot=True, box=220),
    dict(key="toyota180", name="Toyota (H-180)", bw=88.3, bl=125.2, H=18, nx=3, ny=3, gap=25, rot=True, box=180),
    dict(key="front", name="GM Info3 & 3.5 Front", bw=64, bl=140, H=18, nx=5, ny=2, gap=25, rot=False, box=180),
    dict(key="ccm", name="Gen11-CCM CCM", bw=50, bl=95, H=28, nx=6, ny=3, gap=21, rot=False, box=180),
    dict(key="ccm2", name="GM_Gen11 CCM", bw=50, bl=95, H=28, nx=6, ny=3, gap=21, rot=False, box=180),
    dict(key="vim200", name="GM VIM (H-200)", bw=102.3, bl=130, H=25, nx=3, ny=2, gap=25, rot=False, box=200),
    dict(key="honda200", name="Honda (H-200)", bw=128.5, bl=118.1, H=20, nx=3, ny=2, gap=25, rot=True, box=200),
    dict(key="gen12", name="GM Gen 12", bw=121.2, bl=176, H=14, nx=2, ny=2, gap=25, rot=True, box=200),
]


def boards_of(tr):
    sx, sy = (tr["bl"], tr["bw"]) if tr["rot"] else (tr["bw"], tr["bl"])
    g = tr["gap"]
    mx = (W - tr["nx"] * sx - (tr["nx"] - 1) * g) / 2
    my = (D - tr["ny"] * sy - (tr["ny"] - 1) * g) / 2
    assert mx >= 20 and my >= 20, (tr["key"], mx, my)
    return [(mx + i * (sx + g), my + j * (sy + g), mx + i * (sx + g) + sx, my + j * (sy + g) + sy)
            for i in range(tr["nx"]) for j in range(tr["ny"])]


def depressions(boards):
    dep = []  # (rect, floor z)
    for x0, y0, x1, y1 in boards:
        dep.append(((x0 - CLR, y0 - CLR, x1 + CLR, y1 + CLR), Z_LEDGE))
        rel = (x0 + LEDGE, y0 + LEDGE, x1 - LEDGE, y1 - LEDGE)
        dep.append((rel, Z_BASE))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if y1 - y0 >= x1 - x0:  # finger notches on the two long sides
            for a, b in ((x0 - CLR - NOTCH_D, rel[0] + 1), (rel[2] - 1, x1 + CLR + NOTCH_D)):
                dep.append(((a, cy - NOTCH_W / 2, b, cy + NOTCH_W / 2), Z_BASE))
        else:
            for a, b in ((y0 - CLR - NOTCH_D, rel[1] + 1), (rel[3] - 1, y1 + CLR + NOTCH_D)):
                dep.append(((cx - NOTCH_W / 2, a, cx + NOTCH_W / 2, b), Z_BASE))
    return dep


def post_rects(zp):
    # tall posts flare out by (zp-Z_TOP)/K at the base: shift inward so they clear the edge skirt
    x0 = max(POST_X[0], (Z_TOP - T) / K + (zp - Z_TOP) / K + 0.5)
    x1 = x0 + POST_X[1] - POST_X[0]
    out = []
    for y in POST_Y:
        for a, b in ((x0, x1), (W - x1, W - x0)):
            out.append((a, y - POST_LEN / 2, b, y + POST_LEN / 2))
    return out


def cheb(px, py, r):
    """Chebyshev distance from point to rectangle (0 inside)."""
    dx = np.maximum(np.maximum(r[0] - px, px - r[2]), 0)
    dy = np.maximum(np.maximum(r[1] - py, py - r[3]), 0)
    return np.maximum(dx, dy)


def height(px, py, dep, posts, zp):
    edge = np.minimum(np.minimum(px, W - px), np.minimum(py, D - py))
    f = np.minimum(Z_TOP, T + K * edge)                   # skirt down to the table
    for r, h in dep:
        f = np.minimum(f, h + K * cheb(px, py, r))
    for r in posts:
        f = np.maximum(f, zp - K * cheb(px, py, r))
    return f


def grid_lines(dep, posts, zp):
    s = (Z_TOP - T) / K
    xs, ys = [0, W, s, W - s], [0, D, s, D - s]
    for r, h in dep:
        xs += [r[0], r[2]]
        ys += [r[1], r[3]]
        for L in (Z_LEDGE, Z_TOP):
            if L > h:
                d = (L - h) / K
                xs += [r[0] - d, r[2] + d]
                ys += [r[1] - d, r[3] + d]
    d = (zp - Z_TOP) / K
    for r in posts:
        xs += [r[0], r[2], r[0] - d, r[2] + d]
        ys += [r[1], r[3], r[1] - d, r[3] + d]
    xs = np.unique(np.round(np.clip(xs, 0, W), 4))
    ys = np.unique(np.round(np.clip(ys, 0, D), 4))
    return xs, ys


def build_mesh(xs, ys, Z):
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    top = np.stack([X, Y, Z], -1).reshape(-1, 3)
    bot = top - [0, 0, T]
    V = np.vstack([top, bot])
    off = nx * ny
    idx = np.arange(off).reshape(nx, ny)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = [np.c_[a, b, c], np.c_[a, c, d], np.c_[a, c, b] + off, np.c_[a, d, c] + off]
    ring = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])  # CCW from above
    p, q = ring, np.roll(ring, -1)
    faces += [np.c_[p, q + off, q], np.c_[p, p + off, q + off]]
    return V, np.vstack(faces)


def check_closed(F):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, cnt = np.unique(e, axis=0, return_counts=True)
    assert cnt.max() == 1, "inconsistent face orientation"
    _, cnt = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    assert (cnt == 2).all(), "mesh not watertight"


def write_stl(path, V, F):
    tri = V[F].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as fh:
        fh.write(b"PCBA vacuum tray".ljust(80, b" "))
        fh.write(struct.pack("<I", len(F)))
        fh.write(rec.tobytes())


def grow(r, d):
    return (r[0] - d, r[1] - d, r[2] + d, r[3] + d)


def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def check_stack(tr, boards, dep, posts, zp, P):
    """Lower tray + same tray turned 180 deg and lifted by P: no collision, clearance >= 20."""
    for p in posts:  # post footprint must not cut into skirt / pockets
        pb = grow(p, (zp - Z_TOP) / K)
        s = (Z_TOP - T) / K
        assert pb[0] >= s and pb[2] <= W - s and pb[1] >= s and pb[3] <= D - s, (tr["key"], "post vs skirt")
        for r, h in dep:
            assert not overlap(pb, grow(r, (Z_TOP - h) / K)), (tr["key"], "post vs pocket")
    X, Y = np.meshgrid(np.arange(0, W + 0.5, 0.5), np.arange(0, D + 0.5, 0.5), indexing="ij")
    low = height(X, Y, dep, posts, zp)
    up = P + height(W - X, D - Y, dep, posts, zp) - T   # underside of the upper tray
    assert (up - low).min() >= -1e-6, (tr["key"], "trays collide")
    for r in posts:  # upper tray really rests on the posts
        cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        assert abs(P + height(np.array(W - cx), np.array(D - cy), dep, posts, zp) - T - zp) < 1e-6
    clear = min((up[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)]).min() - (Z_LEDGE + tr["H"])
                for x0, y0, x1, y1 in boards)
    assert clear >= MIN_CLEAR, (tr["key"], clear)
    return clear


def main():
    data = []
    for tr in TRAYS:
        P = tr["H"] + STACK_ADD
        zp = Z_TOP + P - T            # post top = underside of the upper tray flange
        boards = boards_of(tr)
        dep, posts = depressions(boards), post_rects(zp)
        xs, ys = grid_lines(dep, posts, zp)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        Z = height(X, Y, dep, posts, zp)
        V, F = build_mesh(xs, ys, Z)
        check_closed(F)
        assert abs(V[:, 2].min()) < 1e-9
        clear = check_stack(tr, boards, dep, posts, zp, P)
        stl = OUT / f"tray_{tr['key']}.stl"
        write_stl(stl, V, F)
        per_box = int(tr["box"] // P)
        print(f"{tr['key']}: {len(boards)} pcs, pitch {P} mm, clearance {clear:.1f} mm, "
              f"{per_box} trays/box, height {zp:.1f} mm, {len(F)} tris, {stl.stat().st_size // 1024} KB")
        data.append(dict(name=tr["name"], key=tr["key"], nx=tr["nx"], ny=tr["ny"], n=len(boards), H=tr["H"],
                         P=P, clear=round(clear, 1), box=tr["box"], perBox=per_box, height=round(zp, 1),
                         xs=xs.round(3).tolist(), ys=ys.round(3).tolist(), z=Z.ravel().round(3).tolist(),
                         boards=[[round(v, 2) for v in b] for b in boards]))
    page = HTML.replace("__DATA__", json.dumps(dict(W=W, D=D, T=T, zl=Z_LEDGE, pcb=PCB, trays=data)))
    (OUT / "tray_preview.html").write_text(page, encoding="utf-8")
    print("ok: tray_preview.html")


HTML = r"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>PCBA tray 3D</title>
<style>
 body{margin:0;font:14px system-ui,sans-serif;background:#eef0f2;overflow:hidden}
 #ui{position:absolute;top:12px;left:12px;background:#fff;padding:10px 12px;border-radius:8px;box-shadow:0 1px 4px #0003;max-width:420px}
 #ui button{margin:0 4px 6px 0;padding:6px 10px;border:1px solid #888;border-radius:6px;background:#fff;cursor:pointer}
 #ui button.on{background:#1d6b3a;color:#fff;border-color:#1d6b3a}
 #info{margin-top:6px;line-height:1.5}
 #hint{position:absolute;bottom:10px;left:12px;color:#555}
</style>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<div id="ui"><div id="btns"></div>
 <label><input type="checkbox" id="showB" checked> Hiện vỉ PCBA</label>
 <label style="margin-left:10px"><input type="checkbox" id="stack"> Chồng 2 tray (xoay 180°)</label>
 <div id="info"></div></div>
<div id="hint">Kéo chuột trái: xoay · chuột phải: di chuyển · lăn chuột: zoom</div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const DATA = __DATA__;
const {W, D, T, zl, pcb} = DATA;
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xeef0f2);
const cam = new THREE.PerspectiveCamera(40, innerWidth/innerHeight, 1, 5000);
cam.up.set(0,0,1); cam.position.set(-150,-520,420);
const ctl = new OrbitControls(cam, renderer.domElement); ctl.target.set(0,0,10);
scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(-300,-400,600); scene.add(sun);
const trayMat = new THREE.MeshStandardMaterial({color:0x26292d, roughness:.55, flatShading:true, side:THREE.DoubleSide});
const pcbMat = new THREE.MeshStandardMaterial({color:0x1f8a3d, roughness:.6});
const compMat = new THREE.MeshStandardMaterial({color:0x6fa8dc, transparent:true, opacity:.35});
const root = new THREE.Group(); root.position.set(-W/2, -D/2, 0); scene.add(root);

function trayGroup(d){
  const g = new THREE.Group(), nx = d.xs.length, ny = d.ys.length;
  const pos = new Float32Array(nx*ny*3);
  for(let i=0;i<nx;i++) for(let j=0;j<ny;j++){const k=i*ny+j; pos.set([d.xs[i], d.ys[j], d.z[k]], 3*k);}
  const idx = [];
  for(let i=0;i<nx-1;i++) for(let j=0;j<ny-1;j++){const a=i*ny+j, b=a+ny; idx.push(a,b,b+1, a,b+1,a+1);}
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos,3)); geo.setIndex(idx);
  g.add(new THREE.Mesh(geo, trayMat));
  const bg = new THREE.Group(); bg.name = 'boards';
  for(const [x0,y0,x1,y1] of d.boards){
    const p = new THREE.Mesh(new THREE.BoxGeometry(x1-x0, y1-y0, pcb), pcbMat);
    p.position.set((x0+x1)/2, (y0+y1)/2, zl+pcb/2); bg.add(p);
    const h = d.H - pcb, ins = Math.min(3, (x1-x0)/6);
    if(h > 0.3){
      const c = new THREE.Mesh(new THREE.BoxGeometry(x1-x0-2*ins, y1-y0-2*ins, h), compMat);
      c.position.set((x0+x1)/2, (y0+y1)/2, zl+pcb+h/2); bg.add(c);
    }
  }
  g.add(bg); return g;
}
let cur = 0;
function show(){
  root.clear();
  const d = DATA.trays[cur], a = trayGroup(d); root.add(a);
  if(document.getElementById('stack').checked){
    const b = trayGroup(d); b.rotation.z = Math.PI; b.position.set(W, D, d.P); root.add(b);
  }
  root.traverse(o => { if(o.name === 'boards') o.visible = document.getElementById('showB').checked; });
  document.querySelectorAll('#btns button').forEach((x,i) => x.classList.toggle('on', i===cur));
  document.getElementById('info').innerHTML =
    `<b>${d.name}</b> · ${d.nx}x${d.ny} = <b>${d.n} vỉ</b>/tray<br>` +
    `Tray ${W}x${D}, cao ${d.height} mm (tính cả trụ) · dày ${T} mm<br>` +
    `Bước chồng ${d.P} mm (H ${d.H} + 28) · khe hở thật tới tray trên ${d.clear} mm<br>` +
    `Thùng cao ${d.box} → <b>${d.perBox} tray</b> = ${d.perBox*d.n} vỉ/thùng`;
}
DATA.trays.forEach((d,i) => { const b = document.createElement('button'); b.textContent = d.name;
  b.onclick = () => { cur = i; show(); }; document.getElementById('btns').appendChild(b); });
document.getElementById('showB').onchange = show; document.getElementById('stack').onchange = show;
show();
addEventListener('resize', () => { cam.aspect = innerWidth/innerHeight; cam.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
renderer.setAnimationLoop(() => { ctl.update(); renderer.render(scene, cam); });
</script></body></html>
"""

if __name__ == "__main__":
    main()
