"""波打つ3D曲面。

ドラッグ: 回転 / ホイール: 拡大縮小
Space: 一時停止 / R: 視点を戻す / S: 画像を保存 / Esc: 終了
"""

import numpy as np
from vispy import app, io, scene
from vispy.color import get_colormap

app.use_app("pyqt6")

N = 120  # 格子の細かさ。重い場合は80などに下げる
HOME = dict(elevation=35, azimuth=30, distance=20)

canvas = scene.SceneCanvas(
    title="Wave surface", keys="interactive", size=(960, 640), bgcolor="#10141c", show=True
)
view = canvas.central_widget.add_view()
view.camera = scene.cameras.TurntableCamera(fov=40, **HOME)

axis = np.linspace(-5, 5, N, dtype=np.float32)
x, y = np.meshgrid(axis, axis, indexing="ij")
r = np.hypot(x, y)
cmap = get_colormap("viridis")


def height(t):
    return np.cos(2.0 * r - 3.0 * t) * np.exp(-0.25 * r) * 1.5


surface = scene.visuals.SurfacePlot(x=axis, y=axis, z=height(0.0), shading="smooth")
surface.shading_filter.light_dir = (-1, -1, -1)
surface.shading_filter.shininess = 60
surface.shading_filter.ambient_light = (1, 1, 1, 0.45)
view.add(surface)

state = {"t": 0.0, "paused": False}


def draw():
    z = height(state["t"])
    colors = cmap.map(((z + 1.5) / 3.0).ravel()).astype(np.float32)
    surface.set_data(z=z, colors=colors)


def update(event):
    if not state["paused"]:
        state["t"] += event.dt
        draw()


@canvas.events.key_press.connect
def on_key(event):
    if event.key is None:
        return
    if event.key.name == "Space":
        state["paused"] = not state["paused"]
    elif event.key.name == "R":
        for name, value in HOME.items():
            setattr(view.camera, name, value)
    elif event.key.name == "S":
        io.write_png("wave_surface.png", canvas.render())
        print("wave_surface.png を保存しました")


draw()
timer = app.Timer(interval=1 / 30, connect=update, start=True)

if __name__ == "__main__":
    app.run()