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

# name = brand + board; "(H-box)" is added from box, the first word groups the list
TRAYS = [
    dict(key="main", name="Renault Main", bw=120, bl=152, H=15, nx=3, ny=2, gap=25, rot=False, box=220),
    dict(key="aivi", name="Renault AIVI, Audio/Main", bw=133, bl=190, H=18, nx=2, ny=2, gap=25, rot=True, box=220),
    dict(key="ccs", name="Renault CCS Access Key", bw=23, bl=57, H=3.5, nx=10, ny=4, gap=20, rot=False, box=180),
    dict(key="info35", name="GM Info3.5 có TUNER", bw=151.1, bl=172.4, H=50, nx=2, ny=2, gap=25, rot=True, box=220),
    dict(key="info35nt", name="GM Info3.5 không TUNER", bw=151.1, bl=172.4, H=30, nx=2, ny=2, gap=25, rot=True, box=220),
    dict(key="byom2", name="GM Byom2+", bw=157, bl=173, H=14, nx=2, ny=2, gap=25, rot=True, box=220),
    dict(key="toyota", name="Toyota", bw=88.3, bl=125.2, H=18, nx=3, ny=3, gap=25, rot=True, box=220),
    dict(key="vim", name="GM Gen11 VIM", bw=102.3, bl=130, H=25, nx=3, ny=2, gap=25, rot=False, box=220),
    dict(key="honda", name="Honda", bw=128.5, bl=118.1, H=20, nx=3, ny=2, gap=25, rot=True, box=220),
    dict(key="toyota180", name="Toyota", bw=88.3, bl=125.2, H=18, nx=3, ny=3, gap=25, rot=True, box=180),
    dict(key="front", name="GM Info3 & 3.5 Front", bw=64, bl=140, H=18, nx=5, ny=2, gap=25, rot=False, box=180),
    dict(key="ccm", name="GM Gen11-CCM CCM", bw=50, bl=95, H=28, nx=6, ny=3, gap=21, rot=False, box=180),
    dict(key="ccm2", name="GM Gen11 CCM", bw=50, bl=95, H=28, nx=6, ny=3, gap=21, rot=False, box=180),
    dict(key="vim200", name="GM VIM", bw=102.3, bl=130, H=25, nx=3, ny=2, gap=25, rot=False, box=200),
    dict(key="honda200", name="Honda", bw=128.5, bl=118.1, H=20, nx=3, ny=2, gap=25, rot=True, box=200),
    dict(key="gen12", name="GM Gen 12", bw=121.2, bl=176, H=14, nx=2, ny=2, gap=25, rot=True, box=200),
    dict(key="p992cid", name="Porsche 992 CID", bw=85, bl=200, H=35, nx=4, ny=1, gap=21, rot=False, box=180),
    dict(key="pdx2cid", name="Porsche Dx2.0 CID", bw=160, bl=192, H=25, nx=2, ny=2, gap=20, rot=True, box=180),
    dict(key="pdx2pid", name="Porsche Dx2.0 PID", bw=73, bl=192, H=25, nx=2, ny=3, gap=25, rot=True, box=180),
    dict(key="pe3cid", name="Porsche E3PA CID", bw=79, bl=192, H=25, nx=2, ny=3, gap=25, rot=True, box=180),
    dict(key="pe3main", name="Porsche E3PA Cluster Main", bw=100, bl=276, H=30, nx=3, ny=1, gap=25, rot=False, box=190),
    dict(key="pg3pid", name="Porsche G3 Dual DID PID", bw=87, bl=251, H=25, nx=4, ny=1, gap=20, rot=False, box=180),
    dict(key="pj1cid", name="Porsche J1 Dual PPR CID", bw=85, bl=200, H=30, nx=2, ny=3, gap=21, rot=True, box=180),
    dict(key="pj1pid", name="Porsche J1 Dual PPR PID", bw=85, bl=233, H=30, nx=4, ny=1, gap=21, rot=False, box=180),
    dict(key="pj1sub", name="Porsche J1 PA Cluster Sub", bw=15, bl=74, H=7, nx=4, ny=10, gap=21, rot=True, box=180),
    dict(key="pj1main", name="Porsche J1 PA Cluster Main", bw=99, bl=285, H=30, nx=3, ny=1, gap=25, rot=False, box=190),
    dict(key="pb34cid", name="Porsche Bentley B34 CID", bw=93, bl=200, H=25, nx=2, ny=3, gap=23, rot=True, box=252),
    dict(key="pe3dpid", name="Porsche E3PA Dual PID", bw=85, bl=233, H=25, nx=4, ny=1, gap=22, rot=False, box=252),
    dict(key="pj1sub120", name="Porsche J1 PA Cluster Sub", bw=15, bl=74, H=5, nx=4, ny=10, gap=21, rot=True, box=120),
    dict(key="pdx2key", name="Porsche Dx2.0 Key ALS", bw=12, bl=45, H=9, nx=6, ny=11, gap=20, rot=True, box=115),
    dict(key="pe3dkey", name="Porsche E3PA Dual Key PID", bw=18, bl=29, H=10, nx=9, ny=9, gap=20, rot=True, box=120),
    dict(key="pg3key", name="Porsche G3 Dual DID Key PID", bw=17, bl=28, H=10, nx=9, ny=9, gap=22, rot=True, box=120),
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


def risks_of(tr, P, zp, n):
    """Trays per box counting the top tray's posts, headroom left, and per-tray risk notes."""
    box = tr["box"]
    per = int((box - zp) // P) + 1          # stack height = (per-1)*P + zp must fit under the lid
    free = box - ((per - 1) * P + zp)
    old = int(box // P)                      # old formula, ignored the top tray's posts
    r = []
    if old > per:
        r.append(("cao", f"Công thức cũ (thùng ÷ bước = {old} tray) cho chồng cao {(old - 1) * P + zp:.0f} mm, "
                         f"vượt thùng {(old - 1) * P + zp - box:.0f} mm. Đúng là {per} tray/thùng; "
                         f"cần thùng cao ≥ {(old - 1) * P + zp:.0f} mm để giữ {old} tray."))
    elif free >= 30:
        r.append(("tb", f"Thừa {free:.0f} mm chiều cao thùng (≈ {free / P:.1f} tray): cân nhắc thùng thấp hơn "
                        f"hoặc giảm chiều cao linh kiện cao nhất."))
    if free < 3:
        r.append(("tb", f"Chồng {per} tray chỉ dư {free:.1f} mm tới nắp: tray lệch hoặc thùng móp là đè nắp."))
    if zp >= 60:
        r.append(("tb", f"Trụ chồng cao {zp:.0f} mm trên tấm {T} mm: đỉnh trụ dễ mỏng/móp khi hút; "
                        f"nên thử tấm 2.0 mm hoặc thêm gân cho trụ."))
    if n >= 18:
        r.append(("thap", f"{n} vỉ nhỏ/tray, hốc chỉ hở {CLR} mm mỗi bên: kiểm dung sai cắt vỉ để vỉ không kẹt."))
    return per, free, r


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
        per_box, free, risks = risks_of(tr, P, zp, len(boards))
        print(f"{tr['key']}: {len(boards)} pcs, pitch {P} mm, clearance {clear:.1f} mm, "
              f"{per_box} trays/box, height {zp:.1f} mm, {len(F)} tris, {stl.stat().st_size // 1024} KB")
        data.append(dict(name=f"{tr['name']} (H-{tr['box']})", key=tr["key"], nx=tr["nx"], ny=tr["ny"], n=len(boards), H=tr["H"],
                         P=P, clear=round(clear, 1), box=tr["box"], perBox=per_box, height=round(zp, 1),
                         free=round(free, 1), risks=risks,
                         xs=xs.round(3).tolist(), ys=ys.round(3).tolist(), z=Z.ravel().round(3).tolist(),
                         boards=[[round(v, 2) for v in b] for b in boards]))
    page = HTML.replace("__DATA__", json.dumps(dict(W=W, D=D, T=T, zl=Z_LEDGE, pcb=PCB, trays=data)))
    (OUT / "tray_preview.html").write_text(page, encoding="utf-8")
    print("ok: tray_preview.html")


HTML = r"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PCBA tray 3D</title>
<style>
 :root{color-scheme:light dark;--bg:light-dark(#fff,#000);--stage:light-dark(#f5f5f7,#0d0d0f);--text:light-dark(#0f1419,#fff);--sub:light-dark(#5c6670,#999);
  --line:light-dark(#e6e9eb,#242424);--fill:light-dark(#eff1f3,#1c1c1e);--glass:light-dark(#ffffffc7,#1c1c1ec7);
  --red:light-dark(#c8101d,#ff5a63);--amber:light-dark(#955800,#ffb340);--blue:light-dark(#0b63c1,#58a9ff)}
 *{box-sizing:border-box}
 body{margin:0;font:15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--text);overflow:hidden;display:flex;height:100vh;height:100dvh}
 button,input,textarea{font:inherit;color:inherit}
 button,summary,.seg label{cursor:pointer;-webkit-tap-highlight-color:transparent;transition:background-color .2s,color .2s,opacity .2s}
 :focus-visible,.seg label:has(:focus-visible){outline:2px solid var(--blue);outline-offset:2px}
 h1,h2,h3{margin:0;line-height:1.25}
 h1{font-size:20px;font-weight:700;padding:16px 12px 4px}
 h3{font-size:13px;font-weight:500;color:var(--sub)}
 .box{color:var(--sub);font-weight:400;white-space:nowrap}
 #list{flex:none;width:272px;overflow:auto;padding:0 8px 16px;border-right:1px solid var(--line);scrollbar-width:thin}
 #list h3{padding:16px 12px 4px}
 #list button{display:block;width:100%;min-height:40px;padding:9px 12px;border:0;border-radius:20px;background:none;text-align:left}
 #list button:hover{background:var(--fill)}
 #list button[aria-current=true]{background:var(--fill);font-weight:600}
 #ui{flex:none;width:372px;overflow:auto;border-right:1px solid var(--line);scrollbar-width:thin}
 #ui>*{padding:16px;border-bottom:1px solid var(--line)}
 #title{position:sticky;top:0;z-index:1;font-size:20px;font-weight:700;padding:14px 16px;background:var(--glass);-webkit-backdrop-filter:blur(20px) saturate(1.8);backdrop-filter:blur(20px) saturate(1.8)}
 #stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
 #stats b{display:block;font-size:30px;line-height:1.15;font-weight:700;letter-spacing:-.02em}
 #stats span{color:var(--sub);font-size:13px}
 #info{margin:0;display:grid;grid-template-columns:auto auto;gap:10px 12px}
 #info dt{color:var(--sub)} #info dd{margin:0;text-align:right;font-weight:500}
 ul{margin:0;padding:0;list-style:none} h2.sec{font-size:17px;font-weight:700;margin-bottom:10px}
 li+li{margin-top:12px}
 li.cao::before,li.tb::before,li.thap::before{display:block;font-size:13px;font-weight:600}
 li.cao::before{content:"Rủi ro cao";color:var(--red)} li.tb::before{content:"Cần chú ý";color:var(--amber)} li.thap::before{content:"Rủi ro thấp";color:var(--blue)}
 .card{border:1px solid var(--line);border-radius:20px;padding:12px;transition:border-color .2s} .card:focus-within{border-color:var(--sub)}
 .card textarea,.card input{width:100%;min-width:0;border:0;outline:0;background:none;padding:4px;font-size:16px} .card ::placeholder{color:var(--sub);opacity:1}
 #note{display:block;min-height:76px;max-height:240px;resize:none;field-sizing:content}
 .save{display:flex;gap:8px;align-items:center;border-top:1px solid var(--line);margin-top:8px;padding-top:10px}
 #save{flex:none;min-height:40px;padding:0 20px;border:0;border-radius:99px;background:var(--text);color:var(--bg);font-weight:600} #save:disabled{opacity:.4;cursor:default}
 #noteMsg{min-height:18px;margin:8px 4px 0;color:var(--sub);font-size:13px}
 summary{display:flex;justify-content:space-between;align-items:center;min-height:44px;margin:-10px 0;font-weight:600;list-style:none} summary::-webkit-details-marker{display:none}
 summary::after{content:"";width:8px;height:8px;margin-right:4px;border:solid var(--sub);border-width:0 2px 2px 0;transform:rotate(45deg);transition:transform .2s} details[open] summary::after{transform:rotate(225deg)}
 details ul{padding-top:18px}
 #view{flex:1;min-width:0;min-height:0;position:relative;overflow:hidden;background:var(--stage)}
 #view canvas{display:block}
 .glass{position:absolute;background:var(--glass);border:1px solid var(--line);-webkit-backdrop-filter:blur(20px) saturate(1.8);backdrop-filter:blur(20px) saturate(1.8);box-shadow:0 4px 24px #0000001a}
 .seg{left:50%;bottom:16px;transform:translateX(-50%);display:flex;padding:4px;border-radius:99px;font-size:14px;font-weight:500;white-space:nowrap}
 .seg label{position:relative;display:flex;align-items:center;min-height:40px;padding:0 16px;border-radius:99px;color:var(--sub)}
 .seg input{position:absolute;opacity:0;pointer-events:none}
 .seg label:hover{color:var(--text)} .seg label:has([type=radio]:checked){background:var(--text);color:var(--bg)}
 .seg label:has([type=checkbox]){margin-left:9px} .seg label:has([type=checkbox])::before{content:"";position:absolute;left:-5px;top:10px;bottom:10px;width:1px;background:var(--line)}
 .seg i{width:8px;height:8px;margin-right:7px;border-radius:50%;border:1.5px solid var(--sub)} .seg :checked+i{background:#2fae57;border-color:#2fae57} .seg label:has([type=checkbox]:checked){color:var(--text)}
 #home{top:16px;right:16px;width:44px;height:44px;border-radius:50%;display:grid;place-items:center;padding:0}
 #hint{position:absolute;top:28px;left:20px;color:var(--sub);font-size:13px;pointer-events:none;transition:opacity .4s} #hint.off{opacity:0}
 @media (max-width:1400px){#list{width:232px} #ui{width:340px}}
 @media (max-width:1200px){#list{width:216px} #ui{width:330px}}
 @media (max-width:950px){#list{width:164px;font-size:14px} #ui{width:270px} #stats b{font-size:24px} .seg{font-size:13px;bottom:10px} .seg label{padding:0 11px}}
 @media (max-width:700px) and (orientation:portrait){body{flex-direction:column} #view{order:-1} #ui{width:auto;height:calc(46% - 60px);border:0} #stats b{font-size:30px}
  h1{display:none} #list{display:flex;align-items:center;width:auto;height:60px;padding:0 12px;border:0;border-block:1px solid var(--line);scrollbar-width:none}
  #list div{display:flex;align-items:center;gap:8px;margin-right:16px} #list h3{padding:0;white-space:nowrap}
  #list button{width:auto;white-space:nowrap;padding:0 16px;border-radius:99px;background:var(--fill)} #list button[aria-current=true]{background:var(--text);color:var(--bg)} #list [aria-current=true] .box{color:inherit;opacity:.7}}
 @media (pointer:coarse){#list button,#save,.seg label{min-height:44px}}
 @media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<nav id="list" aria-label="Chọn vỉ"><h1>Tray hút chân không PCBA</h1></nav>
<main id="ui">
 <h2 id="title"></h2>
 <div id="stats"></div>
 <section><h2 class="sec">Rủi ro của tray này</h2><ul id="risk"></ul></section>
 <section id="noteBox" hidden>
  <h2 class="sec">Ghi chú rủi ro</h2>
  <div class="card"><textarea id="note" maxlength="2000" aria-label="Ghi chú rủi ro" placeholder="Bạn thấy rủi ro gì ở tray này?" disabled></textarea>
  <div class="save"><input id="who" maxlength="60" aria-label="Tên người ghi" placeholder="Tên (không bắt buộc)"><button id="save" disabled>Lưu</button></div></div>
  <div id="noteMsg" role="status">Đang tải ghi chú…</div>
 </section>
 <section><h2 class="sec">Thông số</h2><dl id="info"></dl></section>
 <details><summary>Rủi ro chung (mọi tray)</summary><ul>
  <li class="cao">ESD: tấm phải là vật liệu dẫn/tán điện (điện trở bề mặt 10⁴–10⁹ Ω), đo kiểm từng lô.</li>
  <li class="tb">Tấm 1.5 mm mỏng đi ở góc hốc sâu và đỉnh trụ; kiểm độ dày thực tế sau hút.</li>
  <li class="tb">Chồng xoay 180° xen kẽ: đặt sai chiều là tray lồng vào nhau, đè linh kiện. Cần dấu chỉ chiều.</li>
  <li class="tb">Kích thước vỉ/H linh kiện lấy từ bảng Excel; sai số đo làm hốc chật hoặc khe hở &lt; 20 mm.</li>
  <li class="thap">Vỉ nằm tự do trong hốc: rung khi vận chuyển có thể cọ linh kiện vào thành hốc.</li>
 </ul></details>
 <details><summary>Đề xuất cải tiến</summary><ul>
  <li>Dấu mũi tên/khía góc nổi trên mép tray để xếp đúng chiều xoay 180°.</li>
  <li>Ô dán nhãn phẳng (mã vỉ, số lượng) ở mép tray.</li>
  <li>Gân tăng cứng ở mặt đáy giữa các hàng hốc, giảm võng khi chồng nhiều tầng.</li>
  <li>Góc thoát khuôn ≥ 5° và bo R ≥ 1.5 mm ở góc hốc để tấm ít mỏng, dễ lấy khỏi khuôn.</li>
  <li>Chọn thùng theo chiều cao chồng thật (xem mục rủi ro từng tray) để không thừa/thiếu chỗ.</li>
  <li>Làm 1 mẫu hút thử, chồng đủ 1 thùng, đo khe hở và độ dày trước khi đặt khuôn hàng loạt.</li>
 </ul></details>
</main>
<div id="view"><div id="hint">Kéo để xoay · chuột phải để di chuyển · lăn để zoom</div>
 <button id="home" class="glass" title="Góc nhìn ban đầu" aria-label="Góc nhìn ban đầu"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12a8 8 0 1 0 2.6-5.9M4 4v4.5h4.5"/></svg></button>
 <div class="seg glass">
  <label><input type="radio" name="mode" value="1" checked>1 tray</label>
  <label><input type="radio" name="mode" value="2">Chồng 2 tray</label>
  <label><input type="radio" name="mode" value="box">Đủ 1 thùng</label>
  <label><input type="checkbox" id="showB" checked><i></i>Hiện vỉ</label>
 </div></div>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const DATA = __DATA__;
const {W, D, T, zl, pcb} = DATA;
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(devicePixelRatio);
const view = document.getElementById('view'); view.prepend(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color();
const cam = new THREE.PerspectiveCamera(40, 1, 1, 5000);
cam.up.set(0,0,1); cam.position.set(-150,-520,420);
const ctl = new OrbitControls(cam, renderer.domElement); ctl.target.set(0,0,10);
scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(-300,-400,600); scene.add(sun);
const trayMat = new THREE.MeshStandardMaterial({color:0x26292d, roughness:.55, flatShading:true, side:THREE.DoubleSide});
const pcbMat = new THREE.MeshStandardMaterial({color:0x1f8a3d, roughness:.6});
const compMat = new THREE.MeshStandardMaterial({color:0x6fa8dc, transparent:true, opacity:.35});
const dark = matchMedia('(prefers-color-scheme:dark)');
const paint = () => { scene.background.set(dark.matches ? 0x0d0d0f : 0xf5f5f7); trayMat.color.set(dark.matches ? 0x5b6068 : 0x26292d); };   // black tray needs a lighter grey on black
dark.onchange = paint; paint();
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
let cur = 0, size;             // size = [x, y, z] of what is shown, mm
function fit(){                // keep the viewing angle, back off until all 8 corners are in frame
  const dir = cam.position.clone().sub(ctl.target).normalize();
  const right = new THREE.Vector3(0,0,1).cross(dir).normalize(), up = dir.clone().cross(right);
  const tv = Math.tan(cam.fov*Math.PI/360), th = tv*cam.aspect;
  let dist = 0;
  for(const x of [-.5,.5]) for(const y of [-.5,.5]) for(const z of [-.5,.5]){
    const v = new THREE.Vector3(x*size[0], y*size[1], z*size[2]);
    dist = Math.max(dist, v.dot(dir) + Math.max(Math.abs(v.dot(right))/th, Math.abs(v.dot(up))/tv));
  }
  ctl.target.set(0, 0, size[2]/2);
  cam.position.copy(ctl.target).addScaledVector(dir, dist*1.06);
}
function label(d){              // name, then "(H-220)" in grey, never broken at the hyphen
  const [name, box] = d.name.split(' ('), s = document.createElement('span');
  s.className = 'box'; s.textContent = '(' + box; return [name + ' ', s];
}
function show(){
  root.clear();
  const d = DATA.trays[cur], mode = document.querySelector('input[name=mode]:checked').value;
  const count = mode === 'box' ? d.perBox : +mode;
  for(let i=0;i<count;i++){
    const g = trayGroup(d);   // every second tray turned 180° so the posts land on the flange
    if(i % 2){ g.rotation.z = Math.PI; g.position.set(W, D, i*d.P); } else g.position.z = i*d.P;
    root.add(g);
  }
  if(mode === 'box'){         // carton 500x450 x box height
    const geo = new THREE.BoxGeometry(500, 450, d.box), col = d.free < 3 ? 0xe09b18 : 0x3e8ed0;
    const f = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({color:col, transparent:true, opacity:.07, depthWrite:false}));
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({color:col}));
    for(const o of [f, e]){ o.position.set(W/2, D/2, d.box/2); root.add(o); }
  }
  size = mode === 'box' ? [500, 450, d.box] : [W, D, (count-1)*d.P + d.height];
  root.traverse(o => { if(o.name === 'boards') o.visible = document.getElementById('showB').checked; });
  for(const b of document.querySelectorAll('#list button')){
    const on = +b.value === cur; b.setAttribute('aria-current', on);
    if(on) b.scrollIntoView({block:'nearest', inline:'center'});
  }
  history.replaceState(null, '', '#' + encodeURIComponent(d.key));   // link opens this board
  document.getElementById('title').replaceChildren(...label(d));
  document.getElementById('stats').innerHTML = [[d.n, `vỉ/tray (${d.nx}×${d.ny})`], [d.perBox, 'tray/thùng'], [d.perBox*d.n, 'vỉ/thùng']]
    .map(([v,t]) => `<div><b>${v}</b><span>${t}</span></div>`).join('');
  document.getElementById('info').innerHTML = [
    ['Tray', `${W} × ${D} mm`], ['Cao, tính cả trụ', `${d.height} mm`], ['Độ dày tấm', `${T} mm`],
    ['Bước chồng (H + 28)', `${d.H} + 28 = ${d.P} mm`], ['Khe hở tới tray trên', `${d.clear} mm`],
    [`Chồng ${d.perBox} tray`, `${(d.box - d.free).toFixed(1)} mm`], ['Thùng', `H-${d.box}`], ['Dư tới nắp thùng', `${d.free} mm`]
  ].map(([k,v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  document.getElementById('risk').innerHTML = d.risks.length
    ? d.risks.map(([lv,t]) => `<li class="${lv}">${t}</li>`).join('')
    : '<li>Không thấy rủi ro riêng; xem rủi ro chung bên dưới.</li>';
  showNote();
}
// Shared notes, stored by the Apps Script web app notes.gs. Empty URL = section hidden.
const NOTES_URL = 'https://script.google.com/macros/s/AKfycbwxXRuavIhwrN06tuiAthaoYNRcBh33yzi5TYqxHue6ut8CqQbVGM21WeGzdOLnAlQr/exec';
const $ = id => document.getElementById(id);
let notes = null;                // null until loaded, so nobody overwrites a note they have not seen
const drafts = {};               // unsaved text per board, kept when switching boards
function showNote(msg){
  if(!notes) return;
  const key = DATA.trays[cur].key, n = notes[key], text = drafts[key] ?? n?.text ?? '';
  if($('note').value !== text) $('note').value = text;
  $('note').disabled = false;
  $('save').disabled = !(key in drafts);
  $('noteMsg').textContent = msg || (key in drafts ? 'Chưa lưu.'
    : n ? `Lưu lúc ${new Date(n.time).toLocaleString('vi-VN')}${n.name ? ' · ' + n.name : ''}` : 'Chưa có ghi chú.');
}
async function callNotes(body){  // a plain string body avoids the CORS preflight Apps Script cannot answer
  const r = await fetch(NOTES_URL, body && {method:'POST', body:JSON.stringify(body)});
  if(!r.ok) throw new Error(r.status);
  notes = await r.json();
}
$('note').oninput = () => {
  const key = DATA.trays[cur].key, v = $('note').value;
  if(v === (notes[key]?.text ?? '')) delete drafts[key]; else drafts[key] = v;
  showNote();
};
$('save').onclick = async () => {
  const key = DATA.trays[cur].key, text = drafts[key];
  $('save').disabled = true; $('noteMsg').textContent = 'Đang lưu…';
  try{
    await callNotes({key, name:$('who').value.trim(), text});
    if(drafts[key] === text) delete drafts[key];   // keep anything typed while saving
    showNote();
  }catch{ showNote('Chưa lưu được, kiểm tra mạng rồi bấm Lưu lại.'); }
};
addEventListener('beforeunload', e => { if(Object.keys(drafts).length) e.preventDefault(); });
if(NOTES_URL){
  $('noteBox').hidden = false;
  callNotes().then(() => showNote(), () => { $('noteMsg').textContent = 'Không tải được ghi chú, hãy tải lại trang.'; });
}
const brand = d => d.name.split(' ')[0];
for(const br of new Set(DATA.trays.map(brand))){
  const g = document.createElement('div'), h = document.createElement('h3'); h.textContent = br; g.append(h);
  DATA.trays.forEach((d,i) => {
    if(brand(d) !== br) return;
    const b = document.createElement('button'); b.value = i; b.append(...label(d));
    b.onclick = () => { cur = i; show(); fit(); }; g.append(b);
  });
  $('list').append(g);
}
document.getElementById('home').onclick = () => { ctl.target.set(0,0,10); cam.position.set(-150,-520,420); fit(); };
if(matchMedia('(pointer:coarse)').matches) document.getElementById('hint').textContent = '1 ngón xoay · 2 ngón zoom, di chuyển';
ctl.addEventListener('start', () => document.getElementById('hint').classList.add('off'));
const h = DATA.trays.findIndex(d => d.key === decodeURIComponent(location.hash.slice(1)));
if(h >= 0) cur = h;
document.getElementById('showB').onchange = show;
document.querySelectorAll('input[name=mode]').forEach(x => x.onchange = () => { show(); fit(); });
show();
new ResizeObserver(() => {     // also fires once at start
  const w = view.clientWidth, h = view.clientHeight; if(!w || !h) return;
  const vh = h - 72;               // keep the model above the floating mode bar
  cam.aspect = w/vh; cam.setViewOffset(w, vh, 0, 0, w, h); renderer.setSize(w, h); fit();
}).observe(view);
renderer.setAnimationLoop(() => { ctl.update(); renderer.render(scene, cam); });
</script></body></html>
"""

if __name__ == "__main__":
    main()
