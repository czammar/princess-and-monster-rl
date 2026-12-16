"""Re-render the post videos in the teaser style, from checkpoints.

Dark navy background, checkerboard board, pink princess with gold crown,
red horned monster, translucent vision circles only in the local-vision
extension (total blindness gets no circles: nobody sees anybody).
No retraining: trajectories come from checkpoints/ and fresh networks
with the original init seeds, same starts (2,2)/(7,7) as the originals.
"""

import json
import os
import subprocess

import torch
from PIL import Image, ImageDraw, ImageFont

from dqn import AgenteDQN, _espera_partida, dim_m, simular_dqn
from dqn_blind import DIM, simular_ciegos

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
bold = lambda s: ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"), s)
regular = lambda s: ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans.ttf"), s)
BG = (10, 14, 38)
LIGHT = (168, 182, 230)
FPS = 12
SUB = 2  # subframes per turn (interpolated movement)


def draw_board(d, x0, y0, cell):
    """Checkerboard 10x10 board with border."""
    for r in range(10):
        for c in range(10):
            x, y = x0 + c * cell, y0 + r * cell
            color = (24, 32, 72) if (r + c) % 2 == 0 else (17, 23, 56)
            d.rectangle([x, y, x + cell, y + cell], fill=color)
    d.rectangle([x0, y0, x0 + 10 * cell, y0 + 10 * cell],
                outline=(90, 110, 190), width=2)


def draw_princess(d, cx, cy, s):
    """Pink princess with gold crown; s = icon radius."""
    d.ellipse([cx - s, cy - s, cx + s, cy + s], fill=(236, 72, 153),
              outline=(251, 207, 232), width=max(2, s // 8))
    k = s / 30
    crown = [(cx - 24 * k, cy - 34 * k), (cx - 24 * k, cy - 58 * k),
             (cx - 8 * k, cy - 42 * k), (cx, cy - 64 * k),
             (cx + 8 * k, cy - 42 * k), (cx + 24 * k, cy - 58 * k),
             (cx + 24 * k, cy - 34 * k)]
    d.polygon(crown, fill=(245, 197, 66), outline=(180, 130, 20))
    d.ellipse([cx - 11 * k, cy - 6 * k, cx - 3 * k, cy + 2 * k], fill=(255, 255, 255))
    d.ellipse([cx + 3 * k, cy - 6 * k, cx + 11 * k, cy + 2 * k], fill=(255, 255, 255))
    d.arc([cx - 10 * k, cy + 2 * k, cx + 10 * k, cy + 18 * k],
          start=15, end=165, fill=(255, 255, 255), width=max(2, int(3 * k)))


def draw_monster(d, cx, cy, s):
    """Red monster with horns and fangs; s = icon radius."""
    k = s / 32
    d.polygon([(cx - 26 * k, cy - 22 * k), (cx - 40 * k, cy - 56 * k),
               (cx - 6 * k, cy - 34 * k)], fill=(153, 27, 27))
    d.polygon([(cx + 26 * k, cy - 22 * k), (cx + 40 * k, cy - 56 * k),
               (cx + 6 * k, cy - 34 * k)], fill=(153, 27, 27))
    d.ellipse([cx - s, cy - s, cx + s, cy + s], fill=(220, 38, 38),
              outline=(254, 202, 202), width=max(2, s // 8))
    d.ellipse([cx - 16 * k, cy - 12 * k, cx - 4 * k, cy + 2 * k], fill=(255, 255, 255))
    d.ellipse([cx + 4 * k, cy - 12 * k, cx + 16 * k, cy + 2 * k], fill=(255, 255, 255))
    d.ellipse([cx - 12 * k, cy - 7 * k, cx - 6 * k, cy - 1 * k], fill=(20, 20, 20))
    d.ellipse([cx + 6 * k, cy - 7 * k, cx + 12 * k, cy - 1 * k], fill=(20, 20, 20))
    d.arc([cx - 16 * k, cy + 4 * k, cx + 16 * k, cy + 24 * k],
          start=15, end=165, fill=(255, 255, 255), width=max(2, int(3 * k)))
    d.polygon([(cx - 10 * k, cy + 14 * k), (cx - 4 * k, cy + 14 * k),
               (cx - 7 * k, cy + 24 * k)], fill=(255, 255, 255))
    d.polygon([(cx + 4 * k, cy + 14 * k), (cx + 10 * k, cy + 14 * k),
               (cx + 7 * k, cy + 24 * k)], fill=(255, 255, 255))


def panel(img, x0, y0, cell, p_xy, m_xy, vision, trail_p, trail_m):
    """One board: trails, optional vision circles, icons. Positions in cells (r,c) float.

    Drawn on a board-sized layer so vision circles clip at the border."""
    board = Image.new("RGBA", (10 * cell, 10 * cell), (0, 0, 0, 0))
    d = ImageDraw.Draw(board, "RGBA")
    draw_board(d, 0, 0, cell)
    def px(pos):
        r, c = pos
        return ((c + 0.5) * cell, (r + 0.5) * cell)
    for trail, col in [(trail_p, (236, 72, 153, 110)), (trail_m, (220, 38, 38, 110))]:
        if len(trail) > 1:
            d.line([px(t) for t in trail], fill=col, width=max(2, cell // 12))
    if vision:
        overlay = Image.new("RGBA", board.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay, "RGBA")
        for pos, col in [(p_xy, (236, 72, 153, 64)), (m_xy, (220, 38, 38, 64))]:
            cx, cy = px(pos)
            rad = cell * 2.4
            od.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col)
        board.alpha_composite(overlay)
        d = ImageDraw.Draw(board, "RGBA")
    s = max(9, int(cell * 0.42))
    draw_princess(d, *px(p_xy), s)
    draw_monster(d, *px(m_xy), s)
    img.paste(board, (x0, y0), board)


def ease(u):
    return u * u * (3 - 2 * u)


def interp(traj, t_float):
    """Interpolated (r,c) at fractional turn."""
    i = min(int(t_float), len(traj) - 1)
    if i >= len(traj) - 1:
        return traj[-1]
    u = ease(t_float - i)
    a, b = traj[i], traj[i + 1]
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)


def render(panels, cols, subtitle, caption_fn, out, cell=44):
    """Generic mosaic render. panels: list of dicts with label/traj/cap/vision."""
    rows = (len(panels) + cols - 1) // cols
    board = 10 * cell
    gap_x, gap_y, label_h = 36, 54, 30
    W = cols * board + (cols + 1) * gap_x
    H = 150 + rows * (board + label_h) + (rows - 1) * gap_y + 110
    W += W % 2
    H += H % 2
    frames = []
    total = 60
    times = [0.0] * 8 + [t + s / SUB for t in range(total)
                         for s in range(SUB)] + [float(total)] * 18
    for tf in times:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img, "RGBA")
        d.text((W // 2, 52), "LA PRINCESA Y EL MONSTRUO", font=bold(44),
               fill=(255, 255, 255), anchor="mm")
        d.text((W // 2, 102), subtitle, font=regular(26), fill=LIGHT, anchor="mm")
        turn = min(int(tf), total)
        for i, p in enumerate(panels):
            r, c = divmod(i, cols)
            x0 = gap_x + c * (board + gap_x)
            y0 = 150 + r * (board + label_h + gap_y)
            d.text((x0 + board // 2, y0 + 12), p["label"], font=bold(21),
                   fill=(255, 255, 255), anchor="mm")
            ti = min(turn, len(p["tray_p"]) - 1)
            tj = min(turn, len(p["tray_m"]) - 1)
            panel(img, x0, y0 + label_h, cell,
                  interp(p["tray_p"], tf), interp(p["tray_m"], tf),
                  p["vision"], p["tray_p"][:ti + 1], p["tray_m"][:tj + 1])
            if p["cap"] and turn >= p["cap"]:
                d.text((x0 + board // 2, y0 + label_h + board // 2),
                       "¡capturada!", font=bold(30), fill=(252, 165, 165),
                       anchor="mm", stroke_width=2, stroke_fill=(10, 14, 38))
        cap, sub = caption_fn(turn)
        d.text((W // 2, H - 62), cap, font=bold(34), fill=(255, 255, 255), anchor="mm")
        d.text((W // 2, H - 22), sub, font=regular(24), fill=LIGHT, anchor="mm")
        frames.append(img)
    fdir = f"/tmp/frames-{out}"
    os.makedirs(fdir, exist_ok=True)
    for i, f in enumerate(frames):
        f.save(f"{fdir}/f{i:04d}.png")
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i",
                    f"{fdir}/f%04d.png", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", f"videos/{out}.mp4"],
                   check=True, capture_output=True)
    small = [f.resize((W // 2, H // 2)) for f in frames]
    small[0].save(f"videos/{out}.gif", save_all=True, append_images=small[1:],
                  duration=int(1000 / FPS), loop=0)
    subprocess.run(f"base64 -w 76 videos/{out}.mp4 > videos/{out}.mp4.b64",
                   shell=True, check=True)
    print(f"guardado videos/{out}.mp4/.gif ({len(frames)} frames, {W}x{H})")


def load_blind(seed):
    ckpt = torch.load(f"checkpoints/dqn-ciegos-semilla{seed}.pt", weights_only=True)
    ap, am = AgenteDQN(DIM, seed * 100 + 1), AgenteDQN(DIM, seed * 100 + 2)
    ap.online.load_state_dict(ckpt["princesa"])
    am.online.load_state_dict(ckpt["monstruo"])
    return ap, am


def load_dqn_memory(seed):
    ckpt = torch.load(f"checkpoints/dqn-con-memoria-semilla{seed}.pt",
                      weights_only=True)
    ap = AgenteDQN(5, seed * 100 + 1)
    am = AgenteDQN(dim_m(True), seed * 100 + 2)
    ap.online.load_state_dict(ckpt["princesa"])
    am.online.load_state_dict(ckpt["monstruo"])
    return ap, am


def main():
    ev_blind = json.load(open("results-blind.json"))["aprendida_vs_aprendido"]["seeds"]

    # 1) equilibria-blind: 10 seeds, same game (2,2)/(7,7)
    panels = []
    for seed in range(1, 11):
        ap, am = load_blind(seed)
        tray_p, tray_m, cap = simular_ciegos(ap, am, (2, 2), (7, 7))
        ev = ev_blind[seed - 1]
        panels.append(dict(
            label=f"semilla {seed} · espera {ev['espera_%']:.0f}% · "
                  f"captura {ev['captura_%']:.1f}%",
            tray_p=tray_p, tray_m=tray_m, cap=cap, vision=False))
        print(f"equilibria-blind seed {seed}: "
              f"{'capturada ' + str(cap) if cap else 'sobrevive'}")
    render(panels, 5, "Ceguera total · diez equilibrios, misma partida",
           lambda t: ("Ninguno ve al otro", f"Turno {t} de 60"),
           "equilibria-blind", cell=46)

    # 2) before-after-blind: seeds 1-3
    panels = []
    for seed in (1, 2, 3):
        antes = simular_ciegos(AgenteDQN(DIM, seed * 100 + 1),
                               AgenteDQN(DIM, seed * 100 + 2),
                               (2, 2), (7, 7), eps=0.9, rng_seed=seed)
        ap, am = load_blind(seed)
        despues = simular_ciegos(ap, am, (2, 2), (7, 7))
        for tray, lab in [(antes, f"semilla {seed} · antes de entrenar"),
                          (despues, f"semilla {seed} · después de entrenar")]:
            panels.append(dict(
                label=f"{lab} · espera {_espera_partida(tray[0]):.0f}%",
                tray_p=tray[0], tray_m=tray[1], cap=tray[2], vision=False))
        print(f"before-after-blind seed {seed}: antes cap={antes[2]} "
              f"después cap={despues[2]}")
    render(panels, 2, "Ceguera total · antes y después de entrenar",
           lambda t: ("Nadie ve a nadie", f"Turno {t} de 60"),
           "before-after-blind", cell=52)

    # 3) before-after-dqn: local vision + monster memory, seeds 1-3
    panels = []
    for seed in (1, 2, 3):
        antes = simular_dqn(AgenteDQN(5, seed * 100 + 1),
                            AgenteDQN(dim_m(True), seed * 100 + 2),
                            (2, 2), (7, 7), memoria=True, eps=0.9, rng_seed=seed)
        ap, am = load_dqn_memory(seed)
        despues = simular_dqn(ap, am, (2, 2), (7, 7), memoria=True)
        for tray, lab in [(antes, f"semilla {seed} · antes de entrenar"),
                          (despues, f"semilla {seed} · después de entrenar")]:
            panels.append(dict(
                label=f"{lab} · espera {_espera_partida(tray[0]):.0f}%",
                tray_p=tray[0], tray_m=tray[1], cap=tray[2], vision=True))
        print(f"before-after-dqn seed {seed}: antes cap={antes[2]} "
              f"después cap={despues[2]}")
    render(panels, 2, "Visión local radio 2 · antes y después de entrenar",
           lambda t: ("Cada quien ve al otro solo de cerca", f"Turno {t} de 60"),
           "before-after-dqn", cell=52)


if __name__ == "__main__":
    main()
