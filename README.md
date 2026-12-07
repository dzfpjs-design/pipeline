# 管道提取

从华测手持扫描的 LAS/LAZ 点云里提取直管，每根管子单独建模。这是一个新的桌面程序，不读取、不修改旧的罐体 OSGB 项目。

程序只读打开点云。输出必须写到与源文件分开的目录。壳面半径是拟合半径，不是公称直径 DN。拟合残差是点到圆柱壳的偏差，不是绝对测量精度，也不代表毫米级验收。

## 环境

需要 Python 3.11、3.12 或 3.13。锁定的 numpy 2.4.6 和 pillow 13.0.0 不支持 3.10，numpy 2.5 起才要求 3.12，所以官方组合停在 3.11 能装的最新版本。Mac 上用已经装好的 `python3.11`（这台 M3 Ultra 是 `/Users/dzfpjs/.local/bin/python3.11`，3.11.15 arm64）。不要用系统自带的 Python 3.9。构建脚本不会另装 Python。

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## 启动

```bash
pipeextract
```

默认打开「自动提取」：先载入一个或多个测站的 LAS/LAZ（按各文件 scale/offset 解码，再加上该测站 VLR 或 `_coordinate_transform.txt` 原点，进入同一世界坐标），运行自动圆柱提取，再在待人工列表和 `review_queue.json` 里复查不确定段。「人工辅助追踪」用于待人工或漏提管段的点选/框选，不是默认第一步。PosL 可选；与点云时间没有重叠时仍可按点云形状追踪，不会等待或强制平移轨迹。点一下管壁即可沿管追踪；再点第二点可锁定方向。框选只处理当前高程切片里的范围。轨迹是仪器位置，不是管道中心线。默认只画当前点云、当前切片里确有回波的采集时段，空隙断开。

```bash
python -m pipeextract trace --input 扫描.las --posl 轨迹.PosL --output 独立目录 --seed X Y Z
```

或：

```bash
python -m pipeextract
```

界面是中文。可以添加多个 LAS/LAZ 或整个文件夹，设置世界坐标裁区，调整分块和拟合参数，预览点云，取消正在进行的处理，并在右侧按段查看编号。

命令行：

```bash
pipeextract headers --input /path/to/scans
pipeextract extract --input /path/to/scans --output /path/to/独立目录
pipeextract relink --from /path/to/已有结果 --input /path/to/scans --output /path/to/新目录 --crop ...
```

`relink` 不再跑 RANSAC，只把已有圆柱沿轴线延长并合并共轴分段（平行管保持分开），用于在大点云上补做壳体叠合和长管连接。必须写到新目录。提取流程里的壳体延伸和共轴管延长对超过 250 万点的云同样会运行。

`--crop XMIN YMIN ZMIN XMAX YMAX ZMAX` 使用还原后的世界坐标，单位米。每个 LAS 按自己的文件头比例和偏移解码，再加该测站局部原点；两个测站的局部坐标不能直接合并。不把坐标改成中央经线 117° 或 1985 国家高程。源数据若没有 EPSG、没有垂直基准，结果里就保持为空。

## 输出

独立目录里会有：

- `pipes.json`、`pipes.csv`：逻辑编号、分段编号、类别、状态、壳面半径、长度、轴线、拟合残差、角覆盖、来源文件
- `links.json`：共线空隙、弯头、未解析支管。没有点支持的地方不生成连接网格
- `failures.json`：被拒绝的候选和原因
- `review_queue.json`、`review_queue.csv`：自动提取后需要人工复查的不确定段
- `pipes/分段编号.obj` 与 `.glb`，以及 `scene.obj`、`scene.glb`
- `坐标与单位.txt`、`preview_top.png`、`preview_oblique.png`

顶点是局部米制坐标。世界坐标 = 局部坐标 + `local_origin_world_m`。轴顺序与源 LAS 相同：X 东、Y 北、Z 上。OBJ 和 GLB 都使用这套数值。若三维软件默认 Y 向上，导入时要改成 Z 向上，再和 JSON 里的轴线核对。3ds Max 导入没有在本环境实测。

已接受的直管网格是拟合圆柱的整周，角覆盖写在属性里，不表示背面一定扫到了。待人工的直管只保留观测到的弧。梁或柱候选是矩形截面，不是圆管。大直径竖直圆柱单独编号，不当作已确认工艺管。

## 大数据

点先按平面分块写到输出目录下的临时文件，再一块一块读取邻域。临时文件在导出后删除。不要把约 8200 万点一次性装进内存。预览只用抽稀后的点。

## 测试

```bash
pytest
```

合成测试覆盖多文件不同偏移和比例、相邻平行管不合并、方梁不作为已接受圆管、带空隙的直管不补造中间段、局部大弧不作为工艺管、导出单位和局部原点，以及弯头在有点时建模、没点时保持未解析。这些不是现场精度验收。

真实样块不要放进本仓库。样块放在仓库外之后：

```bash
python scripts/run_sample.py /path/to/pipe_development_sample_fdab.zip /path/to/独立输出目录
```

## 安装包

`dist/pipeextract/` 是在这台 Linux 上打出的目录包，只能在兼容的 Linux 上运行。它不是 Mac 安装包，也不是 Windows 安装包。

运行依赖锁在 `requirements.txt`，构建和测试依赖在 `requirements-dev.txt`。

在对应系统上自己构建，不能由 Linux 交叉编译。脚本只创建 `.venv` 和 `dist/`，不改输入点云。

- Apple Silicon：`scripts/build_macos_arm64.sh` 会找 `python3.11`，或使用环境变量 `PYTHON` 指向已有的 3.11。启动器是 `scripts/pipeextract-macos.command`。构建入口是 `scripts/run_pyinstaller.py`，它导入的模块名是 `PyInstaller`。交接 zip 没有 `.git`，也不会把提交号写进 zip。重建时先设置 `PIPEEXTRACT_COMMIT` 为交接说明里的 40 位提交；这个值优先于 git，git 失败时也不会写成 `unknown`。脚本先写 Info.plist 和冻结用的提交戳，再从内到外做 ad-hoc 签名（身份 `-`，没有 Team ID），然后执行 `codesign --verify --deep --strict`。未公证。verify 通过也不表示 Gatekeeper 会放行。脚本不清除隔离属性，也不关闭 Gatekeeper。Linux 上没有 codesign，不能把这里的检查当成 Mac 签名已经验证。当前锁定版本里，numpy 2.4.6、scipy 1.17.1、lazrs 0.9.0、pillow 13.0.0、psutil 7.2.2 都有 macOS arm64 的 cp311 或 abi3 wheel。PySide6 6.12.0 是 `macosx_14_0_universal2`，含 arm64，要求 macOS 14 或更新。laspy 和 trimesh 是纯 Python。
- Windows x64：`scripts/build_windows.ps1`，启动器 `scripts/pipeextract-windows.bat`。上述带二进制的包都有 `win_amd64` wheel。PySide6 另有 `win_arm64`，本脚本按 x64 编写。Windows 包还没有在 Windows 上构建或验证。

文件头点数达到 500 万且没有裁区时，界面默认停在“取消”，需要点“继续全场”才会开始。命令行同样取消，除非加上 `--allow-full-cloud`。114 万点的样块不受影响。约 8200 万点的全场没有验收。

Mac 上用 79bc465 的冻结包跑过同一份 1140066 点样块，得到 67 个对象；同一提交在 Linux x86_64 上是 75 个。两座参考壳都在，内点数分别是 127126/122194 与 128084/122030。参数、分块和 `rng_seed=7` 相同，初步对象已经是 112 对 114。差出在平台 LAPACK 的特征方向之后，后续随机采样跟着分叉。对象数不是跨平台验收指标。把协方差量化，或把同分候选改成稳定排序，都会把其中一座参考壳从一整段拆成两段，因此拟合计算保持原样。`run_report.json` 记录版本、提交、`rng_seed`、全部参数、Python/numpy/平台，以及每个源文件的 SHA256。同一台机器、同一配置再跑应得到相同分段签名。

GitHub 发布目标还没有对应仓库，不能把这份私有草稿当成已发布。

拟合状态和工艺身份是分开的。界面里“确认为管道 / 不是管道”只写 `identity_decisions.json`，并复制已确认分段到 `confirmed_pipes/`。它不改拟合状态，也不按距离把分段接起来。

点数超过 150 万时走分块邻域，不把整场读进一次提取。这个分支已用真实裁块的受控分片和一份平移副本测过，平移副本不是新的现场。

`failures.json` 的条数不是拒绝总数。`run_report.json` 里的 `failure_total` 和 `failure_z_bands_m` 统计位置去重后的全部拒绝，清单再按原因和 2 m 高度带保留。全场 2270cf1 写出的 250 条是旧代码按内点排序截断的上限。轴线短于待审长度、但内点已经够的记录记为 `short_axis`，不升为直管。大半径竖直切片若圆内点多于壳环，拒绝说明写明这是满盘或楼层，不沿高度补成罐壁。间隙小、轴线异面或没有弯头点的接头仍保持未解析。

## 审查包

```bash
python scripts/make_review_pack.py 输出目录 LAS路径 审查.zip
```

会重读每个 OBJ/GLB，检查局部坐标、世界坐标还原和三角面索引，并写入俯视、斜视、侧视和若干管段截面。压缩包不含原始 LAS。

## 仓库

当前目录是私有草稿，不是最终的 GitHub 仓库。不要把样块、用户坐标或导出的模型提交到公开仓库。指定私有 GitHub 地址之后才能算落到 GitHub。源码交接包不含点云，供以后在授权环境里构建。

## 语义分割路径（实验性，需 PSNet5 与 CUDA）

几何自动提取仍是当前默认可运行路径。分割模型路径用于在有 PSNet5 标注和 CUDA 设备（例如本机 RTX 4090）之后，先把点分成 `pipe / pump / tank / ibeam / rbeam`，再只在 `pipe` 点上调用现有圆柱拟合。不确定段和 `tank` / `pump` / 梁柱进入 `review_queue`，供人工辅助追踪。`tank` 类只是待人工候选，不会把本程序变成罐体提取工具。

本仓库不包含 PSNet5，也不打包官方 ResPointNet++ 权重（上游仍为 TOADD）。不要在没有数据集的情况下开始训练。可选依赖见 `requirements-seg.txt`，不要装进几何提取的默认环境，除非准备训练或推理。

```bash
# 只检查数据与训练日程，不开始训练
pipeextract seg-train --data /path/to/PSNet5 --output /path/to/独立目录 --dry-run

# 用户放好 PSNet5 且 4090 可用之后再训练（默认 CUDA，40 epoch，球半径 2 m，15k 点，0.04 m 体素，留出 Area_3）
pipeextract seg-train --data /path/to/PSNet5 --output /path/to/独立目录

# 在世界坐标 LAS 或裁区上推理，并把 pipe 点交给圆柱拟合
pipeextract seg-infer --input /path/to/crop.las --checkpoint /path/to/best.pt --output /path/to/独立目录
```

输出目录必须与源扫描分开。坐标保持真实世界米制；各测站仍按其 VLR 或 sidecar 原点进入同一世界坐标。
