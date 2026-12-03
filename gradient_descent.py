"""
Gradient Descent on Two-Variable Functions
==========================================
MVC Project: gradient vector, steepest descent, learning rate, convergence.

Run:   python gradient_descent.py
Needs: numpy, matplotlib, pillow   (pip install numpy matplotlib pillow)

Outputs (saved in the "output" folder):
    1_bowl_animation.gif          animated descent over a contour plot
    2_learning_rates.png          effect of different learning rates
    3_starting_points.png         effect of different starting points
    4_tricky_surfaces.png         narrow valley (Rosenbrock) and saddle
    5_valley_animation.gif        animation on the narrow valley
    6_saddle_animation.gif        animation on the saddle surface
    7_line_fit.png                optional: fitting a line to data
"""

import os
import numpy as np
import matplotlib

SHOW_WINDOWS = False          # set True to also pop up the plots
if not SHOW_WINDOWS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

OUT = "output"
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------------
# 1. SURFACES  f(x, y)  and their gradient vectors  grad f = (fx, fy)
# ----------------------------------------------------------------------
def bowl(x, y):
    """f = x^2 + y^2  : perfectly round bowl, minimum at (0, 0)."""
    return x**2 + y**2

def bowl_grad(x, y):
    return np.array([2 * x, 2 * y])


def elliptic(x, y):
    """f = x^2 + 10 y^2 : stretched bowl (steep in y, shallow in x)."""
    return x**2 + 10 * y**2

def elliptic_grad(x, y):
    return np.array([2 * x, 20 * y])


def rosenbrock(x, y):
    """f = (1-x)^2 + 100 (y - x^2)^2 : narrow curved valley, minimum at (1, 1)."""
    return (1 - x) ** 2 + 100 * (y - x**2) ** 2

def rosenbrock_grad(x, y):
    fx = -2 * (1 - x) - 400 * x * (y - x**2)
    fy = 200 * (y - x**2)
    return np.array([fx, fy])


def saddle(x, y):
    """f = x^2 - y^2 + y^4/4 : saddle at (0,0), two minima at (0, +-sqrt2)."""
    return x**2 - y**2 + 0.25 * y**4

def saddle_grad(x, y):
    return np.array([2 * x, -2 * y + y**3])


# ----------------------------------------------------------------------
# 2. GRADIENT DESCENT
#    p_{k+1} = p_k - alpha * grad f(p_k)
# ----------------------------------------------------------------------
def gradient_descent(grad, start, lr, n_iter=100, tol=1e-8, clip=1e6):
    """
    Repeatedly step in the direction of steepest descent (-grad f).

    Returns an array of shape (steps+1, 2) with every point visited.
    Stops early when the gradient is tiny (converged) or when the values
    blow up (diverged).
    """
    p = np.array(start, dtype=float)
    path = [p.copy()]
    for _ in range(n_iter):
        g = grad(*p)
        if np.linalg.norm(g) < tol:          # converged: gradient ~ 0
            break
        p = p - lr * g                       # the descent step
        path.append(p.copy())
        if np.any(np.abs(p) > clip) or not np.all(np.isfinite(p)):
            break                            # diverged
    return np.array(path)


def check_gradient(f, grad, point=(0.7, -0.4), h=1e-6):
    """Sanity check: analytic gradient vs. numerical (finite difference)."""
    x, y = point
    num = np.array([(f(x + h, y) - f(x - h, y)) / (2 * h),
                    (f(x, y + h) - f(x, y - h)) / (2 * h)])
    return np.allclose(num, grad(x, y), rtol=1e-4, atol=1e-4)


# ----------------------------------------------------------------------
# 3. PLOTTING HELPERS
# ----------------------------------------------------------------------
def make_grid(xlim, ylim, n=300):
    xs = np.linspace(*xlim, n)
    ys = np.linspace(*ylim, n)
    X, Y = np.meshgrid(xs, ys)
    return X, Y

def draw_contours(ax, f, xlim, ylim, levels=30, log=False):
    X, Y = make_grid(xlim, ylim)
    Z = f(X, Y)
    if log:                                   # log spacing for steep surfaces
        lv = np.logspace(-1, np.log10(Z.max()), levels)
    else:
        lv = levels
    ax.contourf(X, Y, Z, levels=lv, cmap="viridis", alpha=0.85)
    ax.contour(X, Y, Z, levels=lv, colors="white", linewidths=0.3, alpha=0.6)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

def draw_path(ax, path, color="red", label=None, max_points=None):
    ax.plot(path[:, 0], path[:, 1], "o-", color=color, ms=3, lw=1.2, label=label)
    ax.plot(*path[0], "s", color="white", mec="black", ms=7)     # start
    ax.plot(*path[-1], "*", color="yellow", mec="black", ms=12)  # end


def animate_descent(f, grad, start, lr, xlim, ylim, n_iter, filename,
                    title, log=False, step_every=1, fps=15):
    """Animate the descent path over a contour plot and save as GIF."""
    path = gradient_descent(grad, start, lr, n_iter)
    frames = list(range(0, len(path), step_every))
    if frames[-1] != len(path) - 1:
        frames.append(len(path) - 1)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    draw_contours(ax, f, xlim, ylim, log=log)
    ax.plot(*path[0], "s", color="white", mec="black", ms=8, label="start")
    line, = ax.plot([], [], "o-", color="red", ms=3, lw=1.2)
    head, = ax.plot([], [], "o", color="yellow", mec="black", ms=9)
    text = ax.text(0.02, 0.96, "", transform=ax.transAxes, color="white",
                   va="top", fontsize=9,
                   bbox=dict(facecolor="black", alpha=0.5, pad=3))
    ax.set_title(title)
    ax.legend(loc="lower right")

    def update(k):
        i = frames[k]
        line.set_data(path[: i + 1, 0], path[: i + 1, 1])
        head.set_data([path[i, 0]], [path[i, 1]])
        text.set_text(f"step {i}\nf = {f(*path[i]):.4g}")
        return line, head, text

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=False)
    anim.save(os.path.join(OUT, filename), writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  saved {filename}  ({len(path) - 1} steps, final f = {f(*path[-1]):.3g})")


# ----------------------------------------------------------------------
# 4. EXPERIMENTS
# ----------------------------------------------------------------------
def exp_animation_bowl():
    print("1. Animation on the bowl")
    animate_descent(bowl, bowl_grad, start=(2.5, 2.0), lr=0.1,
                    xlim=(-3, 3), ylim=(-3, 3), n_iter=60,
                    filename="1_bowl_animation.gif",
                    title="Gradient descent on f = x² + y²  (α = 0.1)")


def exp_learning_rates():
    """Same surface, same start, different step sizes."""
    print("2. Learning rate experiment")
    start = (2.5, 2.0)
    rates = [0.01, 0.1, 0.9, 1.05]
    notes = ["too small: slow", "good: converges", "too big: oscillates", "too big: DIVERGES"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for j, (lr, note) in enumerate(zip(rates, notes)):
        path = gradient_descent(bowl_grad, start, lr, n_iter=60)
        ax = axes[0, j]
        lim = 3 if lr < 1 else max(3, np.abs(path).max() * 1.05)
        draw_contours(ax, bowl, (-lim, lim), (-lim, lim))
        draw_path(ax, path)
        ax.set_title(f"α = {lr}  ({note})")

        vals = bowl(path[:, 0], path[:, 1])
        axl = axes[1, j]
        axl.semilogy(vals + 1e-16, "o-", ms=3)
        axl.set_xlabel("iteration")
        axl.set_ylabel("f(x, y)  (log scale)")
        axl.set_title(f"final f = {vals[-1]:.2e}")
        axl.grid(alpha=0.3)
        print(f"  alpha={lr:<5} steps={len(path) - 1:<3} final f={vals[-1]:.3e}")
    fig.suptitle("Effect of the learning rate on f = x² + y²   (start = (2.5, 2.0))", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2_learning_rates.png"), dpi=130)
    plt.close(fig)

    # Theory check: for f = x^2 + y^2 each step multiplies p by (1 - 2*alpha),
    # so it converges only when |1 - 2*alpha| < 1, i.e. 0 < alpha < 1.
    print("  theory: converges only for 0 < alpha < 1  (|1 - 2*alpha| < 1)")


def exp_starting_points():
    """Different starts on a surface with two minima (the saddle surface)
    and on the bowl."""
    print("3. Starting point experiment")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    starts = [(2.5, 2.0), (-2.5, 2.0), (2.0, -2.5), (-2.0, -1.0)]
    colors = ["red", "orange", "cyan", "magenta"]
    ax = axes[0]
    draw_contours(ax, elliptic, (-3, 3), (-3, 3), log=True)
    for s, c in zip(starts, colors):
        path = gradient_descent(elliptic_grad, s, lr=0.05, n_iter=80)
        draw_path(ax, path, color=c, label=f"start {s}")
    ax.set_title("f = x² + 10y²  (α = 0.05): every start reaches (0, 0)")
    ax.legend(fontsize=8)

    ax = axes[1]
    draw_contours(ax, saddle, (-2.5, 2.5), (-2.5, 2.5))
    starts2 = [(1.5, 0.3), (1.5, -0.3), (-1.5, 0.05), (-1.5, -0.05)]
    for s, c in zip(starts2, colors):
        path = gradient_descent(saddle_grad, s, lr=0.1, n_iter=150)
        draw_path(ax, path, color=c, label=f"start {s}")
        print(f"  saddle surface, start {s} -> end ({path[-1, 0]:.2f}, {path[-1, 1]:.2f})")
    ax.set_title("f = x² − y² + y⁴/4: start decides WHICH minimum you reach")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "3_starting_points.png"), dpi=130)
    plt.close(fig)


def exp_tricky_surfaces():
    print("4. Tricky surfaces")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # --- Narrow valley (Rosenbrock) ---------------------------------
    start = (-1.5, 1.5)
    cases = [(0.0005, 5000, "α = 0.0005 (safe but slow)"),
             (0.002, 5000, "α = 0.002 (zig-zags, still slow)"),
             (0.005, 100, "α = 0.005 (too big: DIVERGES, flies off-screen)")]
    for ax, (lr, n, ttl) in zip(axes[0], cases):
        path = gradient_descent(rosenbrock_grad, start, lr, n_iter=n)
        draw_contours(ax, rosenbrock, (-2, 2), (-1, 3), levels=40, log=True)
        ax.plot(path[:, 0], path[:, 1], "-", color="red", lw=0.8)
        ax.plot(*path[0], "s", color="white", mec="black", ms=7)
        ax.plot(*path[-1], "*", color="yellow", mec="black", ms=12)
        ax.plot(1, 1, "x", color="white", ms=10, mew=2)       # true minimum
        ax.set_ylim(-1, 3)
        end = path[-1]
        ax.set_title(f"Narrow valley: {ttl}\nend = ({end[0]:.3g}, {end[1]:.3g}), {len(path) - 1} steps")
        print(f"  Rosenbrock alpha={lr}: end=({end[0]:.3f}, {end[1]:.3f}) after {len(path) - 1} steps")

    # --- Saddle ------------------------------------------------------
    cases = [((1.5, 0.0), "start ON the ridge y = 0:\nstuck at the saddle (0, 0)"),
             ((1.5, 0.001), "tiny nudge in y:\nslides to saddle, then escapes"),
             ((1.5, -0.001), "nudge the other way:\nescapes to the other minimum")]
    for ax, (s, ttl) in zip(axes[1], cases):
        path = gradient_descent(saddle_grad, s, lr=0.1, n_iter=300)
        draw_contours(ax, saddle, (-2.5, 2.5), (-2.5, 2.5))
        draw_path(ax, path)
        ax.plot(0, 0, "x", color="white", ms=10, mew=2)       # the saddle point
        ax.set_title(f"Saddle: {ttl}\nend = ({path[-1, 0]:.2f}, {path[-1, 1]:.2f})")
        print(f"  Saddle start {s}: end=({path[-1, 0]:.3f}, {path[-1, 1]:.3f})")

    fig.suptitle("Gradient descent on tricky surfaces  (white ✕ = special point)", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "4_tricky_surfaces.png"), dpi=120)
    plt.close(fig)


def exp_tricky_animations():
    print("5/6. Animations on tricky surfaces")
    animate_descent(rosenbrock, rosenbrock_grad, start=(-1.5, 1.5), lr=0.0005,
                    xlim=(-2, 2), ylim=(-1, 3), n_iter=5000,
                    filename="5_valley_animation.gif",
                    title="Narrow valley (Rosenbrock), α = 0.0005",
                    log=True, step_every=60)
    animate_descent(saddle, saddle_grad, start=(1.5, 0.001), lr=0.1,
                    xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), n_iter=300,
                    filename="6_saddle_animation.gif",
                    title="Saddle surface: pauses near (0,0), then escapes",
                    step_every=2)


# ----------------------------------------------------------------------
# 5. OPTIONAL: FIT A LINE y = m x + b WITH GRADIENT DESCENT
#    Loss  L(m, b) = (1/n) * sum (m x_i + b - y_i)^2    <- a 2-variable function!
#    dL/dm = (2/n) sum (m x_i + b - y_i) x_i
#    dL/db = (2/n) sum (m x_i + b - y_i)
# ----------------------------------------------------------------------
def load_csv(path="data.csv"):
    """Read a 2-column CSV (x, y). A header row with column names is optional."""
    with open(path, encoding="utf-8-sig") as f:
        first = f.readline().strip().split(",")
    try:
        [float(v) for v in first[:2]]
        skip, xlabel, ylabel = 0, "x", "y"
    except ValueError:
        skip, xlabel, ylabel = 1, first[0].strip(), first[1].strip()
    data = np.loadtxt(path, delimiter=",", skiprows=skip, usecols=(0, 1))
    return data[:, 0], data[:, 1], xlabel, ylabel


def exp_line_fit(csv_path="data.csv"):
    print("7. Fitting a line to data")
    if os.path.exists(csv_path):
        x, y, xlabel, ylabel = load_csv(csv_path)
        print(f"  using real data from {csv_path}  ({len(x)} points)")
    else:
        print(f"  '{csv_path}' not found -> using SYNTHETIC demo data")
        rng = np.random.default_rng(42)
        x = np.linspace(0, 10, 40)
        y = 2.5 * x + 4 + rng.normal(0, 2.0, size=x.size)
        xlabel, ylabel = "x", "y"

    # Standardise x so the loss surface is a round bowl and one learning
    # rate works for any dataset
    mu, sigma = x.mean(), x.std()
    xs = (x - mu) / sigma

    def loss(m, b):
        m = np.asarray(m)[..., None]
        b = np.asarray(b)[..., None]
        return np.mean((m * xs + b - y) ** 2, axis=-1)

    def loss_grad(m, b):
        r = m * xs + b - y
        return np.array([2 * np.mean(r * xs), 2 * np.mean(r)])

    path = gradient_descent(loss_grad, start=(0.0, 0.0), lr=0.1, n_iter=300, tol=1e-6)
    m_s, b_s = path[-1]
    # convert back to the original x units
    m = m_s / sigma
    b = b_s - m_s * mu / sigma
    m_ref, b_ref = np.polyfit(x, y, 1)
    print(f"  gradient descent: y = {m:.4f} x + {b:.4f}   ({len(path) - 1} steps)")
    print(f"  np.polyfit      : y = {m_ref:.4f} x + {b_ref:.4f}   (exact least squares)")
    print(f"  final MSE = {loss(m_s, b_s):.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax = axes[0]
    ax.scatter(x, y, s=22, label="data")
    xx = np.linspace(x.min(), x.max(), 100)
    ax.plot(xx, m * xx + b, "r-", lw=2, label=f"GD fit: y = {m:.3g}x + {b:.3g}")
    ax.set_title("Fitted line"); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.legend()

    # contour ranges adapt to the data (in standardised-slope units)
    ax = axes[1]
    half = np.abs(path - path[-1]).max() * 1.25 + 1e-6      # same range on both axes
    M, B = np.meshgrid(np.linspace(m_s - half, m_s + half, 250),
                       np.linspace(b_s - half, b_s + half, 250))
    Z = loss(M, B)
    ax.contourf(M, B, Z, levels=np.geomspace(max(Z.min(), Z.max() * 1e-4), Z.max(), 30), cmap="viridis")
    ax.plot(path[:, 0], path[:, 1], "o-", color="red", ms=3)
    ax.plot(*path[0], "s", color="white", mec="black", ms=7)
    ax.plot(*path[-1], "*", color="yellow", mec="black", ms=12)
    ax.set_title("Descent path on the loss surface L(m, b)\n(x standardised)")
    ax.set_xlabel("slope m (standardised)"); ax.set_ylabel("intercept b")

    ax = axes[2]
    ax.semilogy(loss(path[:, 0], path[:, 1]), "o-", ms=3)
    ax.set_title("Loss vs. iteration"); ax.set_xlabel("iteration"); ax.set_ylabel("MSE")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "7_line_fit.png"), dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("Checking analytic gradients against finite differences...")
    for name, f, g in [("bowl", bowl, bowl_grad), ("elliptic", elliptic, elliptic_grad),
                       ("rosenbrock", rosenbrock, rosenbrock_grad), ("saddle", saddle, saddle_grad)]:
        print(f"  {name:<11} gradient correct: {check_gradient(f, g)}")
    print()

    exp_animation_bowl()
    exp_learning_rates()
    exp_starting_points()
    exp_tricky_surfaces()
    exp_tricky_animations()
    exp_line_fit()

    print(f"\nDone. Open the '{OUT}' folder to see all results.")
    if SHOW_WINDOWS:
        plt.show()
