"""流れていく2Dのリアルタイム波形(軸つき)。

ドラッグ: 移動 / ホイール: 拡大縮小
Space: 一時停止 / R: 表示範囲を戻す / Esc: 終了

実データを使う場合は read_samples() を書き換える。
"""

import numpy as np
from vispy import app, scene

app.use_app("pyqt6")

RATE = 1000  # 1秒あたりのサンプル数
SECONDS = 5  # 画面に表示する秒数
N = RATE * SECONDS

canvas = scene.SceneCanvas(
    title="Realtime plot", keys="interactive", size=(960, 480), bgcolor="#10141c", show=True
)
grid = canvas.central_widget.add_grid(margin=10, spacing=0)

style = dict(
    axis_color="#8892a6", tick_color="#8892a6", text_color="#c8d0e0",
    axis_font_size=9, tick_font_size=8,
)
y_axis = scene.AxisWidget(orientation="left", axis_label="value", axis_label_margin=45, **style)
y_axis.width_max = 70
grid.add_widget(y_axis, row=0, col=0)
x_axis = scene.AxisWidget(orientation="bottom", axis_label="time [s]", axis_label_margin=35, **style)
x_axis.height_max = 55
grid.add_widget(x_axis, row=1, col=1)

view = grid.add_view(row=0, col=1)
view.camera = "panzoom"
x_axis.link_view(view)
y_axis.link_view(view)
scene.visuals.GridLines(color=(1, 1, 1, 0.25), parent=view.scene)

rng = np.random.default_rng(0)
line_pos = np.zeros((N, 2), dtype=np.float32)
line_pos[:, 0] = np.linspace(-SECONDS, 0, N)
state = {"count": 0, "carry": 0.0, "paused": False}


def read_samples(n):
    """新しいサンプルをn個返す。ここをセンサーやログの読み取りに置き換える。"""
    t = (state["count"] + np.arange(n)) / RATE
    state["count"] += n
    wave = np.sin(2 * np.pi * 1.0 * t) + 0.4 * np.sin(2 * np.pi * 7.0 * t)
    return wave + rng.normal(scale=0.08, size=n)


def push(samples):
    n = len(samples)
    if n == 0:
        return
    line_pos[:-n, 1] = line_pos[n:, 1]
    line_pos[-n:, 1] = samples


def reset_view():
    view.camera.set_range(x=(-SECONDS, 0), y=(-2, 2), margin=0)


push(read_samples(N - 1))
line = scene.visuals.Line(line_pos, color="#4cc9f0", parent=view.scene)
reset_view()


def update(event):
    if state["paused"]:
        return
    wanted = event.dt * RATE + state["carry"]
    n = min(int(wanted), N - 1)
    state["carry"] = wanted - int(wanted)
    push(read_samples(n))
    line.set_data(pos=line_pos)


@canvas.events.key_press.connect
def on_key(event):
    if event.key is None:
        return
    if event.key.name == "Space":
        state["paused"] = not state["paused"]
    elif event.key.name == "R":
        reset_view()


timer = app.Timer(interval=1 / 30, connect=update, start=True)

if __name__ == "__main__":
    app.run()