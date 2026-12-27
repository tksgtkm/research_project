"""学習中のニューラルネットの重み分布を、その場で3D表示する。

横軸: 重みの値 / 奥行き: 学習の進み(いちばん奥が初期値、手前が最新) / 高さと色: 密度
小さなMLP(2-128-128-128-3)をNumPyだけで学習し、渦巻き状の3クラスを分類する。

ドラッグ: 回転 / ホイール: 拡大縮小
1〜4: 層の切り替え / Space: 一時停止 / R: 学習を最初からやり直す / Esc: 終了

自分のモデルで使う場合は、Trainer を step() と weights() を持つクラスに置き換える。
PyTorchなら weights() で [p.detach().cpu().numpy() for p in ...] を返せばよい。
"""

import numpy as np
from vispy import app, scene
from vispy.color import get_colormap

app.use_app("pyqt6")

BINS = 64  # 重みの値の分割数
HISTORY = 96  # 奥行き方向の分割数(偶数)。埋まったら1つおきに間引いて全期間を残す
STEPS_PER_FRAME = 5  # 1コマごとに進める学習ステップ数
INIT_STD = 0.03  # 重みの初期値の標準偏差
VALUE_RANGE = (-0.5, 0.5)  # 表示する重みの範囲(範囲外の割合は画面に表示)


class Trainer:
    """NumPyだけで書いた小さなMLP(tanh + softmax、Adam)。"""

    sizes = (2, 128, 128, 128, 3)

    def __init__(self, seed=0, lr=2e-3):
        self.rng = np.random.default_rng(seed)
        self.lr, self.count, self.loss = lr, 0, float("nan")
        n = 500
        radius = np.tile(np.linspace(0.05, 1, n), 3)
        label = np.repeat(np.arange(3), n)
        angle = radius * 5 + label * 2 * np.pi / 3 + self.rng.normal(scale=0.15, size=3 * n)
        self.x = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
        self.t = np.eye(3)[label]
        self.params = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            self.params += [self.rng.normal(scale=INIT_STD, size=(a, b)), np.zeros(b)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def gradients(self, x, t):
        """損失と、self.params と同じ並びの勾配を返す。"""
        acts = [x]
        last = len(self.params) // 2 - 1
        for i in range(last + 1):
            h = acts[-1] @ self.params[2 * i] + self.params[2 * i + 1]
            acts.append(np.tanh(h) if i < last else h)
        logits = acts[-1] - acts[-1].max(axis=1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(axis=1, keepdims=True)
        loss = -np.mean(np.sum(t * np.log(prob + 1e-12), axis=1))
        grads = [None] * len(self.params)
        delta = (prob - t) / len(x)
        for i in range(last, -1, -1):
            grads[2 * i] = acts[i].T @ delta
            grads[2 * i + 1] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.params[2 * i].T) * (1 - acts[i] ** 2)
        return loss, grads

    def step(self):
        idx = self.rng.integers(len(self.x), size=128)
        loss, grads = self.gradients(self.x[idx], self.t[idx])
        self.count += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= self.lr * (m / (1 - 0.9**self.count)) / (
                np.sqrt(v / (1 - 0.999**self.count)) + 1e-8
            )
        self.loss = loss if np.isnan(self.loss) else 0.95 * self.loss + 0.05 * loss

    def weights(self):
        """層ごとの重み(バイアスは除く)。"""
        return self.params[::2]


LAYERS = len(Trainer.sizes) - 1
edges = np.linspace(*VALUE_RANGE, BINS + 1)
WIDTH, DEPTH, HEIGHT = 10.0, 10.0, 3.0  # 画面上での大きさ
xs = np.linspace(-WIDTH / 2, WIDTH / 2, BINS, dtype=np.float32)
ys = np.linspace(DEPTH / 2, -DEPTH / 2, HISTORY, dtype=np.float32)  # 最後の行が手前

canvas = scene.SceneCanvas(
    title="Weight distribution", keys="interactive", size=(960, 640), bgcolor="#10141c", show=True
)
view = canvas.central_widget.add_view()
view.camera = scene.cameras.TurntableCamera(
    fov=40, elevation=32, azimuth=25, distance=19, center=(0, 0, 0.5)
)
view.camera.depth_value = 1e3  # 奥行きの精度を上げる(既定値だと稜線が乱れる)
cmap = get_colormap("viridis")

surface = scene.visuals.SurfacePlot(
    x=xs, y=ys, z=np.zeros((BINS, HISTORY), dtype=np.float32), shading="smooth"
)
surface.shading_filter.light_dir = (1, 1, -1)
surface.shading_filter.ambient_light = (1, 1, 1, 0.6)
surface.shading_filter.specular_light = (1, 1, 1, 0.1)
view.add(surface)

for value in np.linspace(*VALUE_RANGE, 5):
    pos_x = np.interp(value, VALUE_RANGE, (-WIDTH / 2, WIDTH / 2))
    scene.visuals.Text(
        f"{value:+.2f}", pos=(pos_x, -DEPTH / 2 - 0.6, 0), color="#c8d0e0", font_size=9,
        parent=view.scene,
    )
for label, pos_y in (("step 0", DEPTH / 2), ("latest", -DEPTH / 2)):
    scene.visuals.Text(
        label, pos=(WIDTH / 2 + 0.3, pos_y, 0), color="#c8d0e0", font_size=9, anchor_x="left",
        parent=view.scene,
    )
info = scene.visuals.Text(
    "", pos=(16, 24), color="white", font_size=11, anchor_x="left", parent=canvas.scene
)

state = {"paused": False, "layer": 1}


def density(weights):
    """範囲内の重みのヒストグラム(面積が「範囲内の割合」になる密度)。"""
    counts, _ = np.histogram(weights, bins=edges)
    return counts / weights.size / (edges[1] - edges[0])


def record():
    """全層の分布を1行追加する。いっぱいになったら1つおきに間引く。"""
    if state["rows"] == HISTORY:
        state["history"][:, : HISTORY // 2] = state["history"][:, ::2].copy()
        state["rows"] = HISTORY // 2
        state["interval"] *= 2
    for i, w in enumerate(state["trainer"].weights()):
        state["history"][i, state["rows"]] = density(w)
    state["rows"] += 1


def restart():
    state["trainer"] = Trainer()
    state["history"] = np.zeros((LAYERS, HISTORY, BINS), dtype=np.float32)
    state["rows"], state["interval"], state["frame"] = 0, 1, 0
    record()  # 学習前の分布


def draw():
    i, trainer, rows = state["layer"], state["trainer"], state["rows"]
    # 記録済みの行を奥行き全体に引き伸ばして表示する
    index = np.linspace(0, rows - 1, HISTORY).round().astype(int)
    z = state["history"][i, index].T
    z = z / max(z.max(), 1e-9)
    surface.set_data(z=z * HEIGHT, colors=cmap.map(z.ravel()).astype(np.float32))
    w = trainer.weights()[i]
    outside = np.mean((w < VALUE_RANGE[0]) | (w > VALUE_RANGE[1]))
    info.text = (
        f"layer {i + 1}/{LAYERS}  {w.shape[0]}x{w.shape[1]}   step {trainer.count}   "
        f"loss {trainer.loss:.3f}   std {w.std():.3f}   outside {outside:.1%}"
    )


def update(event):
    if state["paused"]:
        return
    for _ in range(STEPS_PER_FRAME):
        state["trainer"].step()
    state["frame"] += 1
    if state["frame"] % state["interval"] == 0:
        record()
    draw()


@canvas.events.key_press.connect
def on_key(event):
    if event.key is None:
        return
    name = event.key.name
    if name == "Space":
        state["paused"] = not state["paused"]
    elif name == "R":
        restart()
        draw()
    elif name in [str(n + 1) for n in range(LAYERS)]:
        state["layer"] = int(name) - 1
        draw()


restart()
draw()
timer = app.Timer(interval=1 / 30, connect=update, start=True)

if __name__ == "__main__":
    app.run()