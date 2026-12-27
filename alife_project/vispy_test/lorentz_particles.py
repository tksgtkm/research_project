"""ローレンツ方程式に従って流れる粒子。

ドラッグ: 回転 / ホイール: 拡大縮小
Space: 粒子を止める / R: 粒子を初期状態に戻す / Esc: 終了
"""

import numpy as np
from vispy import app, scene
from vispy.color import Colormap

app.use_app("pyqt6")

N = 30_000  # 粒子数。重い場合は減らす
DT = 0.005
SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0

canvas = scene.SceneCanvas(
    title="Lorenz particles", keys="interactive", size=(960, 640), bgcolor="black", show=True
)
view = canvas.central_widget.add_view()
view.camera = scene.cameras.TurntableCamera(
    fov=45, distance=75, elevation=12, azimuth=40, center=(0, 0, 25)
)

rng = np.random.default_rng(0)
cmap = Colormap(["#2b1a8f", "#a4168f", "#f2703f", "#fde725"])  # 遅い → 速い


def initial_positions():
    return (rng.normal(scale=8.0, size=(N, 3)) + (0, 0, 25)).astype(np.float32)


def velocity(p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    return np.column_stack((SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z))


def step(p):
    """2次のルンゲ=クッタ法(中点法)で1ステップ進める。"""
    return p + DT * velocity(p + 0.5 * DT * velocity(p))


state = {"pos": initial_positions(), "paused": False}

markers = scene.visuals.Markers(parent=view.scene)
# 加算合成にすると、粒子が重なった部分が明るく光る
markers.set_gl_state("additive", depth_test=False, blend=True)


def draw():
    pos = state["pos"]
    speed = np.linalg.norm(velocity(pos), axis=1)
    colors = cmap.map(np.clip(speed / 200.0, 0, 1)).astype(np.float32)
    colors[:, 3] = 0.2
    markers.set_data(pos, face_color=colors, edge_width=0, size=3)


def update(event):
    if not state["paused"]:
        state["pos"] = step(state["pos"])
        draw()
    view.camera.azimuth += 0.2


@canvas.events.key_press.connect
def on_key(event):
    if event.key is None:
        return
    if event.key.name == "Space":
        state["paused"] = not state["paused"]
    elif event.key.name == "R":
        state["pos"] = initial_positions()


draw()
timer = app.Timer(interval=1 / 30, connect=update, start=True)

if __name__ == "__main__":
    app.run()