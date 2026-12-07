"""Schematic drawing of the road section."""
import numpy as np

# ---- 3D road block (Road view tab)

# (name, base colour, stone size in cells, contrast, stone share)
LAYER_STYLE = {"Asphalt layer": ("#3b4046", 1, 0.10, 0.10), "Base layer": ("#8a8a85", 3, 0.28, 0.30),
               "Subbase layer": ("#cdb48a", 2, 0.20, 0.22), "Subgrade (not to scale)": ("#7d5f4b", 2, 0.16, 0.10)}

def _texture(rng, nz, nx, col, size, contrast, share):
    import matplotlib.colors as mc
    """per-cell colours: grain noise plus lighter/darker stones of the given size (cells)"""
    base = np.array(mc.to_rgb(col))
    g = rng.normal(0, contrast * 0.5, (nz, nx))
    if size > 1:
        stones = rng.random((nz // size + 1, nx // size + 1))
        st = np.kron(stones, np.ones((size, size)))[:nz, :nx]
        g = g + np.where(st < share, contrast * 1.6, 0) - np.where(st > 1 - share * 0.6, contrast * 1.2, 0)
    else:
        sp = rng.random((nz, nx)); g = g + np.where(sp < 0.06, contrast * 2.2, 0)      # a few lighter aggregate chips in the asphalt
    rgb = np.clip(base[None, None, :] * (1 + g[:, :, None]) + g[:, :, None] * 0.25, 0, 1)
    out = np.ones((nz, nx, 4)); out[:, :, :3] = rgb
    return out

def draw_road3d(ax, ac, base, sub, iri, label="", exag=4.0, title_color="black"):
    import matplotlib.colors as mc
    from matplotlib.patches import Patch
    """schematic 3D block: wavy top surface (size grows with IRI) with lane marks, and textured layers on the front and side faces.
    Layer thicknesses are in proportion to each other; the depth as a whole is exaggerated against the width and length."""
    rng = np.random.default_rng(7)
    W, L = 7.0, 22.0
    th = [max(float(v or 0.0), 0.0) / 1000.0 * exag for v in (ac, base, sub)]
    sg = max(sum(th) * 0.5, 0.25)
    ax.clear()
    nx, ny = 29, 150
    xs = np.linspace(0, W, nx); ys = np.linspace(0, L, ny)
    X, Y = np.meshgrid(xs, ys)
    wave = (0.55*np.sin(2*np.pi*Y/2.6+0.4)+0.8*np.sin(2*np.pi*Y/5.3+1.9)+1.0*np.sin(2*np.pi*Y/9.0+2.8)+0.6*np.sin(2*np.pi*Y/16+1.0))
    wave = wave / np.sqrt(np.mean(wave**2))
    amp = min(0.014 * max(float(iri), 0.0), 0.07, max(0.4 * th[0], 0.02))      # capped so the waves never cut through the asphalt layer
    Z = wave * amp * (1 + 0.12*np.cos(np.pi*X/W))
    fc = np.empty(X.shape + (4,)); fc[:] = mc.to_rgba("#4a4f55")
    fc[:, :, :3] = np.clip(fc[:, :, :3] * (1 + rng.normal(0, 0.05, X.shape))[:, :, None], 0, 1)
    dash = (np.floor(Y / 1.6).astype(int) % 2 == 0); cx = nx // 2
    fc[:, cx][dash[:, cx]] = mc.to_rgba("#f5f5f5")
    for c in (1, nx - 2):
        fc[:, c] = mc.to_rgba("#f5f5f5")
    ax.plot_surface(X, Y, Z, facecolors=fc, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    names = [("Asphalt layer", ac), ("Base layer", base), ("Subbase layer", sub), ("Subgrade (not to scale)", None)]
    z_top = 0.0; handles = []
    for (nm, val), t in zip(names, th + [sg]):
        if t <= 0:
            continue
        col, size, contrast, share = LAYER_STYLE[nm]
        z_bot = z_top - t
        nzc = 12
        s = np.linspace(0, 1, nzc + 1)[:, None]
        # front face (plane y = 0): columns follow x, the top edge of the asphalt follows the wavy surface
        nxf = 110; xf = np.linspace(0, W, nxf)
        ftop = (np.interp(xf, xs, Z[0, :]) if z_top == 0.0 else np.full(nxf, z_top))[None, :]
        Zf = z_bot + (ftop - z_bot) * s
        Xf = np.tile(xf, (nzc + 1, 1)); Yf = np.zeros((nzc + 1, nxf))
        tex = _texture(rng, nzc, nxf - 1, col, size, contrast, share)
        ax.plot_surface(Xf, Yf, Zf, facecolors=tex, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        # side face (plane x = W), a little darker
        stop = Z[:, -1][None, :] if z_top == 0.0 else np.full((1, ny), z_top)
        Zs = z_bot + (stop - z_bot) * s
        Ys = np.tile(ys, (nzc + 1, 1)); Xs = np.full((nzc + 1, ny), W)
        tex2 = _texture(rng, nzc, ny - 1, col, size, contrast, share); tex2[:, :, :3] *= 0.78
        ax.plot_surface(Xs, Ys, Zs, facecolors=tex2, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        handles.append(Patch(facecolor=col, edgecolor="white", label=f"{nm}: {val:g} mm" if val is not None else nm))
        z_top = z_bot
    ax.set_xlim(0, W); ax.set_ylim(0, L); ax.set_zlim(z_top, 0.25)
    ax.set_box_aspect((W, L * 0.8, 6.5)); ax.view_init(elev=22, azim=-58); ax.set_axis_off()
    if label:
        ax.set_title(label, fontsize=10, fontweight="bold", color=title_color)
    return handles

def road_surface_shape(x):
    """fixed pseudo-random surface shape (sum of waves of 2 to 25 m), normalised to unit RMS"""
    y = 0.0
    for wl, ph, a in ((2.3, 0.4, 0.5), (3.7, 1.9, 0.7), (6.1, 2.8, 1.0), (9.4, 0.9, 1.0), (14.0, 4.1, 0.8), (24.0, 2.2, 0.6)):
        y = y + a * np.sin(2 * np.pi * x / wl + ph)
    return y / float(np.sqrt(np.mean(np.square(y))))

def road_amplitude_mm(iri):
    """illustrative size of the waves (mm RMS): grows in proportion to IRI (about 1 mm per m for 1 m/km, drawn x3 for visibility)"""
    return 3.0 * max(float(iri), 0.0)
