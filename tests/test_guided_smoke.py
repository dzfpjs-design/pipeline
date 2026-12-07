"""无头界面冒烟：加载真实样本，点选追踪，导出并重读网格。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SAMPLE = Path("/cursor/stores/bot/pipe_scaner1_handoff/posl-guided-sample")
LAS = SAMPLE / "east_circles_Z56.5-59.5.las"
POSL = SAMPLE / "trajectory_full_stride11.PosL"


def test_offscreen_pick_exports_a_readable_mesh(tmp_path: Path):
    if not LAS.is_file() or not POSL.is_file():
        return
    import subprocess
    import sys

    script = r"""
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QApplication
from pipeextract.guided import GuidedPanel
app = QApplication([])
panel = GuidedPanel()
panel.resize(960, 700)
panel.show()
app.processEvents()
panel.load_las(os.environ['LAS'])
panel.load_posl(os.environ['POSL'])
app.processEvents()
seed = np.array([346571.994, 3587510.685, 56.9])
panel._run_seed(seed, None)
out = Path(os.environ['OUT'])
panel.output_dir = str(out)
panel._export()
image = panel.view.raster_image()
image.save(str(out / 'guided_view.png'))
(out / 'ok').write_text(panel.status.text(), encoding='utf-8')
"""
    env = os.environ.copy()
    env.update({"QT_QPA_PLATFORM": "offscreen", "LAS": str(LAS), "POSL": str(POSL), "OUT": str(tmp_path), "PYTHONPATH": "src"})
    subprocess.run([sys.executable, "-c", script], check=False, env=env, cwd=str(Path(__file__).resolve().parents[1]))
    assert (tmp_path / "ok").is_file(), "无头追踪没有写完"
    obj = next((tmp_path / "pipes").glob("*.obj"))
    text = obj.read_text(encoding="utf-8")
    assert "v " in text and "f " in text
    assert obj.with_suffix(".glb").stat().st_size > 100
    assert (tmp_path / "guided_view.png").stat().st_size > 1000
