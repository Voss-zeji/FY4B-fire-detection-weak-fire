# 模块 1 工作流 · FY‑4B AGRI 原生活动火点识别

## 顶刊规范论文初稿重写、官方 FHS 同场对比与全套 7 幅 600 DPI 主图重绘（2026 年 12 月 31 日）

[双语顶刊初稿 HTML（CPST-Fire）](results/module3/manuscript/fy4b_causal_fire_manuscript.html) · [Fig. 1 方法框架](results/module3/manuscript/figures/fig01_framework_overview.png) · [Fig. 2 空间范围](results/module3/manuscript/figures/fig02_study_area_and_coverage.png) · [Fig. 3 昼夜实景](results/module3/manuscript/figures/fig03_regional_detection_visual.png) · [Fig. 4 模块消融](results/module3/manuscript/figures/fig04_module_ablation_and_mechanisms.png) · [Fig. 5 文献与 FHS 对比](results/module3/manuscript/figures/fig05_accuracy_benchmark_sota_fhs.png) · [Fig. 6 空间精度分布](results/module3/manuscript/figures/fig06_spatial_accuracy_distribution.png) · [Fig. 7 FRP 与跨星验证](results/module3/manuscript/figures/fig07_frp_tiers_and_multisensor_validation.png)

- **论文重写与范式升级**：对标 *Journal of Remote Sensing* / *ISPRS P&RS* / *Remote Sensing of Environment* / *IEEE TGRS* 规范重写双语初稿（默认英文主稿 + 一键切换中文版），方法统一命名为 **`CPST-Fire`**，彻底去除内部工程代号与碎片化像元计数，以遥感图像识别精度（F1、Precision、Recall、1-cell Operational F1、背景虚警降幅、FRP 梯度、空间分布与 95% 置信区间）为核心脉络；极轨参考精炼归类为 **VIIRS** 与 **MODIS** 两类临近时间/多时窗产品。
- **官方 FY-4B FHS 同场实测与空间精度汇总**：直接读取 G 盘 2024 年 3 月官方 `FY-4B L2 FHS` 匹配全部 71 次扫描（312 窗、991,660 个质量有效像元），在相同参考口径下 `FY-4B FHS` 昼夜宏平均严格 F1 为 `0.0426`（白天 `0.0740`、夜间 `0.0112`；1 格 F1 `0.0883`；`≥10 MW` 业务 F1 `0.3200`），而 `CPST-Fire` 达 **`0.2125`**（5.0 倍，增益 `+16.99 pp`，95% CI `[+13.64, +18.69]`）、1 格 F1 **`0.3500`**（4.0 倍）、`≥10 MW` 业务 F1 **`0.6763`**。派生汇总表位于 [fhs_march2024_benchmark.csv](results/module3/manuscript/data/fhs_march2024_benchmark.csv)、[spatial_accuracy_summary.csv](results/module3/manuscript/data/spatial_accuracy_summary.csv)、[ablation_summary.csv](results/module3/manuscript/data/ablation_summary.csv)。
- **7 幅主图重绘与双轮高分视觉 QA**：由 Codex（`gpt-6.2-sol`）编写 [manuscript_data.py](src/module3/manuscript_data.py) 与 [manuscript_figures.py](src/module3/manuscript_figures.py) 重绘全部 7 幅 600 DPI `Helvetica` 纯白底 PNG（183 mm 双栏宽，单文件 `196–378 KB < 1 MB`，纯海岸线无国界线，25°N 标定比例尺），经两位独立高分辨率视觉审稿专家两轮严格审查 **7/7 全部 `PASS`**，并通过 [test_manuscript_figures.py](tests/module1/test_manuscript_figures.py) 全自动数值对账与链接校验。

## 昼间去趋势强化、3×3 空间峰锐化与全五基准锁测（第 6A–6B 阶段，2026 年 12 月 31 日）

[算法流程与真实白天火场视觉效果](results/module3/coverage/stage6_day_sharpen/stage6_fig1_algorithm_and_day_visual.png) · [五代自研与六篇顶刊全基准精度对比](results/module3/coverage/stage6_day_sharpen/stage6_fig2_five_gen_and_lit_benchmark.png) · [选择锁](results/module3/coverage/stage6_day_sharpen/selection_lock.json) · [评测锁](results/module3/coverage/stage6_day_sharpen/stage6b_evaluation_lock.json) · [五基准总表](results/module3/coverage/stage6_day_sharpen/stage6b_comparison.csv) · [配对置信区间](results/module3/coverage/stage6_day_sharpen/stage6b_intervals.csv) · [实火审计表](results/module3/coverage/stage6_day_sharpen/stage6b_multisensor_audit.csv) · [Terra 夜间表](results/module3/coverage/stage6_day_sharpen/stage6b_modis_terra_night.csv) · [空间 439 诊断表](results/module3/coverage/stage6_day_sharpen/stage6b_spatial_439.csv)

**结论。** 本阶段针对第 5 阶段白天仍沿用单帧 R21、未能释放连续多帧与空间抗光晕能力的短板，构建了零延迟实时主推模型 **`stage6_causal`**：引入区域同步太阳增温去趋势、太阳天顶角/耀光与云边闪烁扰动特征、3×3/5×5 局部空间拉普拉斯峰锐化特征，训练三套互补 5 折 2D+T 深度网络家族（`CausalUNet2DT`、`SubpixelMSSTFv2`、`CausalConvNeXt2DT`，后者显式使用 `exact_1cell_halo` 硬负样本区分火核与 1 格扩散光晕），结合 3×3 空间概率峰对比（Soft-NMS）与基于 `cal` UTC-date 留一交叉验证的锚定融合，在严格零泄漏前提下（不接触 `dev` 与任何留出/盲测集）锁定模型。全部 5 大基准（含 330/330 逐窗 SHA-256 精确匹配 Stage 5D 的历史 Stage 3 特征矩阵）锁测完成（`state="complete"`）：
- **`FINAL (2026-03-26..31)` 白天盲测（18 窗，固定阈值）**：严格同格 `F1` 从 `0.3375` 跃升至 **`0.3779`**（**`+4.05 pp`**，95% CI `[+3.45, +4.84]`），综合分 `J` 从 `0.2020` 升至 **`0.2266`**（`+2.46 pp`，CI `[+1.89, +3.22]`），1-cell 全火点 `F1` 暴涨 **`+5.71 pp`**（`0.5109 → 0.5680`），同时白天告警数下降 `183` 条（`9,156 → 8,973`）、`unknown` 光晕下降 `452` 条（`4,885 → 4,433`）、纯背景 `bg` 下降 **`12.9%`**（`838 → 730`），领先最佳 2025–2026 顶刊 `GUARD-Net` **`+2.39 pp` 严格 F1 / `+9.04 pp` 1-cell F1**。
- **`FINAL` 夜间盲测（24 窗）**：固定阈值同告警量（`10,380`）下严格 `F1` `0.3769 → 0.3794`（较初代 `residual` **`+5.45 pp`**），`J` `0.3253 → 0.3286`（较 `residual` **`+4.88 pp`**），1-cell 全火点 `F1` **`+0.71 pp`**（CI `[+0.18, +1.45]`），纯背景误报 `bg` 再降 **`15.9%`**（`1,653 → 1,391`，较 `residual` 累计降 **`66.3%`**）；全局等额告警（`14,469`）下夜间严格 `F1` 达 **`0.3858`**（`+1.23 pp` vs Stage 5）。
- **业务 1-cell 调和 F1（`op_ge3_f1` / `op_ge10_f1`）突破 `0.80` 里程碑**：在 `FINAL` 盲测上，夜间 `≥10 MW` 达 **`0.9028`**（破 `0.90`）、白天 `≥10 MW` 从 `0.7918` 跃升至 **`0.8462`**（新破 `0.80`）、夜间 `≥3 MW` 从 `0.7971` 升至 **`0.8124`**（新破 `0.80`）、白天 `≥3 MW` 从 `0.6485` 升至 **`0.6981`**（`+4.96 pp`）；`±1h` 多传感器交叉审计实际精确率达 **`93.10%`**（白天 `95.33%`、夜间 `91.17%`），`proxy F1@1h = 0.5084`（昼夜首次双双超过 `0.50`）。
- **跨年大考与客观边界**：`march2024`（312 窗）白天严格 `F1` **`+2.97 pp`**（1-cell **`+6.15 pp`**），宏平均严格 `F1` `0.1972 → 0.2125`（`+1.52 pp`，CI `[+0.63, +2.31]`），大幅领先全部 6 篇顶刊（最高 `LEAP` `0.1460`）；`spatial2024`（71 窗）1-cell `F1` `+1.40 pp`（CI `[+0.21, +2.54]`），夜间孤立极弱火 1-cell 命中升至五代最高 **`9/439`**（严格同格仍受 4 km 传感器信噪比限制为 `0/439`）；`FINAL MODIS-Terra` 前半夜（12 窗）`terra30` 同格/1-cell 召回升至 `79.44% / 89.09%`（`terra80` 1-cell `96.03%`）。客观局限：仅 18 窗的 `native2026` 1-cell 全火点 `F1` 提升 `+0.91 pp`（`0.2104 → 0.2196`），但白天严格同格 `F1` 回落 `−2.20 pp`（宏平均 `−1.23 pp`），如实记录不事后调参。

### 资产校验与核心五基准对比

- **冻结锁与重型存储**：Stage 6A-v2 选择锁 [selection_lock.json](results/module3/coverage/stage6_day_sharpen/selection_lock.json) SHA-256 = `e17bff3f69fca9768db95196dd2812a70474bae437aac44e21959950056b3522`（`dev` 重放 0.0 漂移、0 告警差异）；Stage 6B 评测锁 [stage6b_evaluation_lock.json](results/module3/coverage/stage6_day_sharpen/stage6b_evaluation_lock.json) SHA-256 = `48b38e6648eca56e184381380f632a1447fff0c2eba73f68c5fe8d5ad15766e4`（`state="complete"`，`blocked={}`，复用全部 118 项 FINAL/切片缓存哈希）。模型权重、特征与逐窗推理归档存于 `G:\01_FY卫星档案\FY4B\AGRI\03_试验样本与特征\fy4b_fire_expansion\stage6_day_sharpen\`；Google Drive 2024 补充 13 国 FIRMS 目录（ID `1hjrMJ9SAQX6TX6aLqn3zkMLTZIvYFyin`）保持纯云端流式读取，本地零 CSV 残留。
- **固定工作点（`fixed`）核心汇总（严格 VIIRS 昼夜宏平均；`Terra` 行展示 `terra30 r=0 / r=1` 召回率）**：

| 基准（窗数） | `residual` F1 / 1cAll / op10 | `subpixel` F1 / 1cAll / op10 | `multiframe_causal` F1 / 1cAll / op10 | **`stage6_causal` F1 / 1cAll / op10** | 最佳顶刊 F1 / 1cAll | `stage6 − stage5` 严格 F1 95% CI |
|---|---|---|---|---|---|---|
| **FINAL 盲测（42w，宏平均）** | 0.3209 / 0.4851 / 0.7901 | 0.3312 / 0.4959 / 0.8018 | 0.3572 / 0.5207 / 0.8379 | **0.3787 / 0.5528 / 0.8745** | GUARD-Net 0.3450 / 0.4703 | **`+0.0215 [+0.0164, +0.0266]`** |
| **其中 FINAL 白天（18w）** | 0.3169 / 0.4891 / 0.7683 | 0.3375 / 0.5109 / 0.7918 | 0.3375 / 0.5109 / 0.7918 | **0.3779 / 0.5680 / 0.8462** | GUARD-Net 0.3540 / 0.4776 | **`+0.0405 [+0.0345, +0.0484]`** |
| **其中 FINAL 夜间（24w）** | 0.3249 / 0.4810 / 0.8118 | 0.3249 / 0.4810 / 0.8118 | 0.3769 / 0.5306 / 0.8840 | **0.3794 / 0.5376 / 0.9028** | GUARD-Net 0.3361 / 0.4630 | `+0.0024 [−0.0046, +0.0068]`（1cAll **`+0.0071`**） |
| **2024 三月（312w，宏平均）** | 0.1662 / 0.2888 / 0.5403 | 0.1853 / 0.2988 / 0.5844 | 0.1972 / 0.3174 / 0.6423 | **0.2125 / 0.3500 / 0.6763** | LEAP 0.1460 / 0.2755 | **`+0.0152 [+0.0063, +0.0231]`** |
| **2024 空间留出（71w，宏平均）** | 0.0754 / 0.1648 / 0.3974 | 0.0738 / 0.1554 / 0.3920 | 0.0815 / 0.1665 / 0.4257 | **0.0839 / 0.1805 / 0.4482** | LEAP 0.0607 / 0.1460 | `+0.0024 [−0.0101, +0.0125]`（1cAll **`+0.0140`**） |
| **2026 原生（18w，宏平均）** | 0.1271 / 0.1831 / 0.3298 | 0.1376 / 0.2031 / 0.3764 | 0.1370 / 0.2104 / 0.3936 | 0.1247 / **0.2196** / 0.3845 | LEAP 0.1074 / 0.1825 | `−0.0123 [−0.0202, −0.0039]`（1cAll `+0.0091`） |
| **FINAL Terra 夜间（12w）** | 79.7% / 87.1%（9,962 警） | 79.7% / 87.1%（9,962 警） | 77.9% / 87.3%（7,497 警） | **79.4% / 89.1%**（7,497 警） | GUARD-Net 76.1% / 84.8% | `terra80` r=0/1 **`87.3% / 96.0%`** |

- **验证与代码入口**：全套测试 `pytest -p no:cacheprovider -q -ra tests/module1` 通过 **`378 passed, 130 subtests passed, 0 failed, 0 skipped`**；Stage 6 全部 CSV/JSON/600 DPI PNG 产物均严格 `< 500 KB`。代码入口：[stage6_features.py](src/module3/stage6_features.py) · [stage6_models.py](src/module3/stage6_models.py) · [stage6_train.py](src/module3/stage6_train.py) · [stage6_validation.py](src/module3/stage6_validation.py) · [stage6_anchor.py](src/module3/stage6_anchor.py) · [stage6_eval.py](src/module3/stage6_eval.py) · [stage6_figures.py](src/module3/stage6_figures.py) · [test_stage6_day_sharpen.py](tests/module1/test_stage6_day_sharpen.py)。

## 连续多帧因果融合、2025–2026 顶刊横评与封存 FINAL 独立盲测（第 5A–5D 阶段，2026 年 12 月 31 日）

[算法与逐步视觉效果](results/module3/coverage/multiframe_bench/fig0_algorithm_and_stepwise_visual.png) · [四代自研与六篇顶刊精度对比](results/module3/coverage/multiframe_bench/fig1_lit_and_multiframe_benchmark.png) · [FINAL 夜间盲测与 Terra 验证](results/module3/coverage/multiframe_bench/fig2_final_night_blind_test.png) · [多传感器实火审计](results/module3/coverage/multiframe_bench/fig3_multisensor_unknown_audit.png) · [选择锁](results/module3/coverage/multiframe_bench/selection_lock.json) · [盲测预登记](results/module3/coverage/multiframe_bench/blind_test_preregistration.json) · [评测锁](results/module3/coverage/multiframe_bench/evaluation_lock.json)

**结论。** 本阶段系统调研并复现评测了 6 种 2025–2026 遥感顶刊静止卫星火点识别方法（*RSE* 2026 `DCAF` 与 `GUARD-Net`、*IEEE TGRS* 2026 `ASFWDA` 与 `LEAP-Transformer`、*JAG* 2025 `MSSTF`、*SRS* 2026 `MTG-FCI FTA`），均未超过我们既有单帧/亚像元基线；将 `MSSTF` 双尺度时空注意力、`GUARD-Net` Focal Loss 与我们的 5 帧 `Hole3_off` 物理残差因果堆叠融合，得到零延迟实时主推模型 **`multiframe_causal`**（白天沿用 `R21`，夜间采用连续 5 帧因果物理+时空融合）。在严格先锁后测的全新封存 **`FINAL (2026-03-26..31)` 独立夜间盲测（24 窗）** 中，`multiframe_causal` 固定阈值夜间综合分 `J` 从 `0.2798` 跃升至 **`0.3253`**（`+4.55 pp`，配对 95% CI `[+3.25, +5.52]`），全火点 `F1` 从 `0.3249` 升至 **`0.3769`**（`+5.20 pp`，CI `[+3.77, +6.22]`），夜间精确率由 `29.34%` 升至 **`40.02%`**，同时夜间告警量下降 **`-28.3%`**（`14,469 → 10,380`）、`bg` 告警砍掉 **`-59.9%`**（`4,126 → 1,653`）；同告警预算下极弱火（`<3 MW`）多抓 **`+332`** 个（`1,990 → 2,322`，CI `[+184, +474]`），显著领先全部 6 篇顶刊方法。在 12 个无同期 VIIRS 目录检出的 **MODIS-Terra 前半夜（`11–16 UTC`）独立盲测窗**中，`terra80` 1 格内召回率达 **`96.83%`**（`122/126`）。多传感器实火审计证实 `unknown` 告警 **`100.0%`** 在 1 格 ±7.5 min 对应真实卫星火点、`bg` 告警在 ±1h / ±24h 确认率高达 **`36.2%–67.0%` / `48.3%–76.7%`**（`FINAL` ±1h 实际精确率达 **`91.9%`**）。唯一未突破项是 2024 空间留出夜间严格同格孤立极弱火（仍 `0/439`，1 格内 `7/439`；14 个模型均无法在控告警下突破该 4 km 传感器物理信噪比极限）。

### 数据资产、冻结锁与核心指标

- **云端与本地多传感器资产**：2024 周边 13 国（老挝、印度、孟加拉、尼泊尔、不丹、斯里兰卡、巴基斯坦、日本、韩国、朝鲜、菲律宾、澳大利亚、台湾地区）39 份 FIRMS CSV 共 `4,325,193` 行（`347.98 MB`）**仅保存在 Google Drive**（目录 ID `1hjrMJ9SAQX6TX6aLqn3zkMLTZIvYFyin`，清单 ID `1IYOPl4ltTZ7XIVscXn63LLCBFCJVplZe`，本地索引 [firms_2024_extra_drive.json](results/module3/coverage/multiframe_bench/firms_2024_extra_drive.json)），评测时纯内存流式校验 SHA-256，本地零 CSV 残留。2026 年 3 月使用本地 VIIRS 三星（SNPP/NOAA-20/NOAA-21）+ MODIS Terra/Aqua（`DL_FIRE_M-C61_860236.zip`）。重型 6 帧缓存与回放归档位于 `G:\01_FY卫星档案\FY4B\AGRI\03_试验样本与特征\fy4b_fire_expansion\stage5_multiframe\`。
- **先锁后测指纹**：Stage 5C 选择锁 `selection_lock.json` SHA-256 = `e5a830046ebb8f7e36bbb8ab999c18e287c210bf036cb9932aa2800d1e2b7eed`（38 份权重）；Stage 5D `FINAL` 54 窗同扫描零重叠预登记锁 `blind_test_preregistration.json` SHA-256 = `1b3ae00938d826dba89f97556c53d15e33b81c7c22f1ac9da37863ea7c8b569a`（每 UTC 日 4 夜 + 2 Terra 夜 + 3 昼）。
- **核心汇总（严格 VIIRS 口径；10,000 次配对 UTC-date block bootstrap，种子 19）**：

| 数据集与时相 | `residual` J / F1 | `subpixel` J / F1 | `diag_r46` J / F1 | `multiframe_causal` J / F1 | 最佳顶刊（固定 / 同额 J） | `causal − residual` J 95% CI |
|---|---:|---:|---:|---:|---|---|
| **FINAL 夜间盲测（24 窗，固定）** | 0.2798 / 0.3249 | 0.2798 / 0.3249 | 0.3060 / 0.3522 | **0.3253 / 0.3769** | GUARD-Net 0.2879 / 0.2920 | **`+0.0455 [+0.0325, +0.0552]`** |
| **FINAL 昼夜宏平均（42 窗，固定）** | 0.2306 / 0.3209 | 0.2409 / 0.3312 | 0.2540 / 0.3448 | **0.2637 / 0.3572** | GUARD-Net 0.2484 / MSSTF 0.2357 | **`+0.0331 [+0.0233, +0.0417]`** |
| **2024 三月宏平均（312 窗，固定）** | 0.1196 / 0.1662 | 0.1309 / 0.1853 | 0.1295 / 0.1838 | **0.1407 / 0.1972** | LEAP 0.1000 / 0.0983 | **`+0.0212 [+0.0141, +0.0292]`** |
| **2024 空间留出夜间（37 窗，固定）** | 0.0689 / 0.0836 | 0.0689 / 0.0836 | 0.0948 / 0.1169 | **0.0799 / 0.0990**（同额 **0.0809**） | DCAF_cal 0.0505 / ASFWDA 0.0477 | `+0.0111 [−0.0024, +0.0213]` |
| **2026 原生宏平均（18 窗，固定）** | 0.0761 / 0.1271 | 0.0820 / 0.1376 | 0.0839 / 0.1359 | **0.0815 / 0.1370**（同额 0.0825） | LEAP 0.0630 / 0.0762 | 4 日样本，区间跨零 |

- **轨道与审计说明**：2026 年 3 月 MODIS Aqua 过境地方时已漂移至约 15:00/03:00、Terra 在 10:00/22:00，与 VIIRS（13:30/01:30）错开，因此以 VIIRS 过境时刻选取的 2026 窗口在 ±450 s 同步并集新增为 0（±30 min / ±1h 内 MODIS 分别命中 `104 / 423` 格）；2024 年 3 月同步并集新增 `18` 格（空间留出 `16` 格）。`stage5d_intervals.csv` 体积 `2.26 MB`（超 1 MB 提交确认阈值），保留于本地并受 `evaluation_lock.json` 哈希校验，暂未提交至 Git。全套测试 `pytest -p no:cacheprovider -q -ra tests/module1` 通过 **`371 passed, 130 subtests passed, 0 failed, 0 skipped`**。入口：[multiframe_data.py](src/module3/multiframe_data.py) · [lit_baselines.py](src/module3/lit_baselines.py) · [multiframe_model.py](src/module3/multiframe_model.py) · [multiframe_catalog.py](src/module3/multiframe_catalog.py) · [multiframe_metrics.py](src/module3/multiframe_metrics.py) · [multiframe_eval.py](src/module3/multiframe_eval.py) · [multiframe_figures.py](src/module3/multiframe_figures.py)。

## 亚像元背景反演与极弱火识别（第 1–4 阶段，2026 年 12 月 30 日）

[63 轮优化轨迹](results/module3/coverage/subpixel_bg/subpixel_progression.png) · [留出比较与配对区间](results/module3/coverage/subpixel_bg/subpixel_holdout_comparison.png) · [空间留出夜间 439 格诊断](results/module3/coverage/subpixel_bg/subpixel_spatial_439_audit.png) · [选择锁](results/module3/coverage/subpixel_bg/selection.json) · [回放核验记录](results/module3/coverage/subpixel_bg/evaluation.json)

**结论。** 保留开发集锁定的 `subpixel`（白天 R21，夜间沿用 `residual`）作为下一轮独立验证的研究候选。2024 年 3 月 312 窗共同域的昼夜等权 J 提高 0.011310，全部增益来自白天。相对 residual，共同域多发 1,001 格（+9.11%），全部火点多命中 329 格，极弱火多命中 15 格，孤立极弱火净增 0 格。空间留出 71 窗和 2026 年 18 窗的 J 差值区间均跨零，孤立极弱火同格命中分别由 2 降为 0、由 1 降为 0。现阶段保留原残差基线作对照，不提升夜间诊断分支。**2026-03-26 至 2026-03-31 的 FINAL 继续封存。** 本次是已登记窗口的历史回顾，不能作为独立业务验收。

### 冻结过程和评价口径

- 第 1 阶段在 `G:\01_FY卫星档案\FY4B\AGRI\03_试验样本与特征\fy4b_fire_expansion\` 建立 433 窗多日缓存、552 个扩充拟合窗和 555 个自监督背景窗。[扩充清单摘要](results/module3/coverage/subpixel_bg/stage1_summary.json)中的 `manifest.json` SHA-256 为 `cbf4f40ee46707a053b5d24ba619c51a4d73d5f77255903e4b5e8473d3bf0af1`。每个先验日取目标时刻前 18 小时至 10 天内、同一 UTC 时刻前后 45 分钟内最近的有效配对，等距取较早时次。逐窗核对登记名、几何、时相、先验日期及 NPZ 和回执的 SHA-256。[扩充入口](src/module3/expand_data.py) · [多日背景](src/module3/multiday.py)
- 第 2 阶段和后续 Hole3 试验用 33 个验证窗的 450,085 个晴空目标核查背景。完整历史下，环带均值、中心单格盲区 Hole1、3×3 盲区 Hole3 的 C07 均方根误差依次为 1.443、0.534、0.768 K。早停集低于 3 MW 参考对目录背景的 PR-AUC，旧 z13 为 1.213%，关闭短时历史的 Hole3 辐射残差 Z_R 为 2.709%，温差 Z_fire 为 2.722%。[背景验证](results/module3/coverage/subpixel_bg/validation.csv) · [Hole3 验证](results/module3/coverage/subpixel_bg/hole3_validation.json) · [早停分离度](results/module3/coverage/subpixel_bg/hole3_early.csv) · [信号定义](src/module3/subpixel_inversion.py)
- 第 3、3B、3C 阶段共 63 轮，3,230 个提升步、461 个训练轮次。开发集更新要求昼夜等权 J 至少增加 0.005，同时满足分时相性能和告警量约束。仅 R01、R02、R21 通过。主模型白天 R21 的阈值为 −0.10172490162354059，夜间按旧残差分数减去原阈值后与 0 比较。`selection.json` SHA-256 为 `502613e133e6b322c9966a652bc43f908da3db38ba2ee5e1c738765abb719015`。[训练约定](results/module3/coverage/subpixel_bg/stage3_protocol.json) · [轮次](results/module3/coverage/subpixel_bg/stage3_rounds.csv) · [分时相得分](results/module3/coverage/subpixel_bg/stage3_scores.csv) · [训练曲线](results/module3/coverage/subpixel_bg/stage3_curves.csv) · [模型与发报](src/module3/subpixel_model.py)
- 第 4 阶段先核验选择锁、全部试验及权重、两套背景权重、残差与预算评估记录和四个归档，再按预定策略一次回放 330 窗。逐窗从真实 L1、CLM 和因果缓存重算 149 路特征。C07 和有效域与冻结输入逐格一致，2024 年原生域、共同域和重算残差分数与残差归档一致。2026 年按冻结原生窗核对掩膜、标签和分数。预算基线直接使用归档决策。没有重新拟合、调参、移动阈值或根据留出结果改选模型。逐窗分数、掩膜和回执保存在上述 G 盘目录的 `stage4_eval\`，含 `lock.json`、`march.npz`、`holdout.npz`、同名 JSON 及 `raw.json`。[锁定回放](src/module3/subpixel_eval.py) · [制图入口](src/module3/subpixel_figures.py)

**未获提升的夜间诊断分支。** 三者统一标记为 `diagnostic_companion`，白天均用 R21。下表索引从 0 起，指原试验记录的 `options.night`。R46 分组策略在原始历史和 FY 残差历史均至少两帧时走历史充足分支。其余情况走 R03。校准参数、权重和阈值照录原始记录。

| 夜间分支 | 试验 / 索引 | 组成与旧分数权重 | 阈值 | 校准 J | 开发 J | 开发极弱 / 孤立 / 告警 |
|---|---|---|---:|---:|---:|---:|
| `diag_r24` | R24 / 2 | R24，0.40 | −0.048109158 | 0.265591 | 0.246197 | 55 / 7 / 873 |
| `diag_r46_regime` | R46 / 25 | R24、R25 或 R03，0.20 | −0.197794487 | 0.272624 | 0.240312 | 54 / 7 / 888 |
| `diag_r46_poor_iso` | R46 / 65 | R24、R25、R07 或 R03，0.35 | −0.170026352 | 0.270524 | 0.197181 | 52 / 8 / 1,223 |

R24 相对锁定组合的开发集等权 J 增量为 0.004800，低于更新门槛。R46 选项 25 为指定无回退分组策略。选项 65 是 16 个在开发集原始短时历史不足组命中 1 / 24 的策略中，校准 J 最高的首个并列选项。其历史不足分支偏移量为 0.40，开发告警已超过夜间上限 993。

### 分区结果和同额比较

[分区总表](results/module3/coverage/subpixel_bg/comparison.csv) · [全部指标](results/module3/coverage/subpixel_bg/summary.csv) · [逐日计数](results/module3/coverage/subpixel_bg/daily.csv) · [逐窗负担](results/module3/coverage/subpixel_bg/burden.csv) · [配对变化](results/module3/coverage/subpixel_bg/paired.csv) · [配对区间](results/module3/coverage/subpixel_bg/intervals.csv) · [同额排名](results/module3/coverage/subpixel_bg/equal_budget.csv)

J = 0.4 × 全部火点 F1 + 0.3 × 低于 10 MW 的 F1 + 0.3 × 低于 3 MW 的 F1。分时相平均为主指标，合并格次指标另算。各档 F1 均计入目录背景和未定告警，已命中的高功率参考不惩罚低功率档。`known_joint` 另行排除未定告警。目录背景不等同于证实无火。开发集沿用原登记支持，2024 年 3 月 19–28 日按共同域，2026 年 3 月 22–25 日按原生域。空间留出是三月总体的子集，不能重复加总。

| 样本（窗） | residual | budget | subpixel | R24 | R46 分组 | R46 缺历史专项 | 主模型减 residual 的 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|---|
| 开发（21） | 0.172115 | 0.178035 | 0.198536 | 0.203335 | 0.200393 | 0.178827 | +0.009778 至 +0.043845 |
| 2024 三月（312） | 0.119562 | 0.118035 | 0.130872 | 0.129599 | 0.129522 | 0.130767 | +0.009735 至 +0.012927 |
| 其中其余区域（241） | 0.133929 | 0.131970 | 0.146166 | 0.147192 | 0.141583 | 0.144933 | +0.009728 至 +0.016517 |
| 其中空间留出（71） | 0.052365 | 0.053082 | 0.051503 | 0.056744 | 0.064491 | 0.063142 | −0.003467 至 +0.002904 |
| 2026 原生（18） | 0.076096 | 0.072793 | 0.082039 | 0.079272 | 0.083894 | 0.087536 | −0.011956 至 +0.032383 |

各样本按相同 UTC 日成组配对抽样，种子 19，10,000 次，取差值第 2.5 和 97.5 百分位。开发集、2024 年三月、2026 年分别有 4、10、4 个 UTC 日。缺任一时相参考的宏平均重采样无法计分，有效次数分别为 9,941、10,000、9,942。区间仅作描述，开发集已用于选择。三月主模型相对预算模型的等权 J 增量为 0.012837（0.010571 至 0.014990）。

- **白天增益与负担。** 三月白天 J 从 0.083281 升至 0.105901，夜间维持 0.155843。合并全部火点 F1 从 0.164569 升至 0.186234，同格命中 1,791 → 2,120 / 10,774，极弱火 482 → 497 / 3,986，孤立组 67 → 67 / 1,578（新增和丢失各 9 格）。原生告警 11,474 → 12,436，共同域 10,992 → 11,993，其中目录背景 5,276 → 4,605，未定 3,925 → 5,268。空间留出极弱火 35 → 33 / 1,175，孤立组 2 → 0 / 576。2026 年全部火点 F1 从 0.116860 升至 0.130569，告警 1,122 → 1,147，极弱火 13 → 12 / 214，孤立组 1 → 0 / 86。
- **同额排名。** 对每个分区分别按时相全局、逐窗两种方式降序取足旧模型名额，同分保留登记次序和栅格顺序。原生域和共同域各自匹配，不能以裁剪后的名额代替实际发报。三月主模型在 10,992 个共同域告警下，等权 J 分别为 0.130056 和 0.123286，极弱火分别命中 487 和 482 格，孤立组 62 和 65 格。白天排序有增益，逐窗同额时极弱火增加量消失。2026 年两种同额 J 分别为 0.082340 和 0.073187，样本不足以判断可迁移性。

### 空间留出夜间的 439 个孤立极弱火

[逐格、分层及告警量曲线](results/module3/coverage/subpixel_bg/spatial_439_audit.csv) · [物理量分位数与分离度](results/module3/coverage/subpixel_bg/spatial_439_signals.csv)。37 个夜窗含 12 个原生支持为空的窗口，按全部 37 窗计算平均负担。共同域有 214,229 格，低于 3 MW 的参考有 959 格。沿用同次扫描、同一时相跨窗 5×5 邻域内仅中心一个 0 < FRP < 10 MW 参考且中心低于 3 MW 的定义。下表各命中对依次为同格、行列各差不超过 1 格的一对一命中，容差匹配只用于位置核查。两种同额均取共同域 494 格。

| 分支 | 固定工作点原生 / 共同告警 | 共同告警 / 窗 | 命中 / 439 | 缺短时历史 / 250 | 全局同额 | 逐窗同额 |
|---|---:|---:|---:|---:|---:|---:|
| residual | 503 / 494 | 13.35 | 0 / 8 | 0 / 2 | 0 / 8 | 0 / 8 |
| budget | 503 / 494 | 13.35 | 0 / 8 | 0 / 1 | 0 / 8 | 0 / 8 |
| subpixel | 503 / 494 | 13.35 | 0 / 8 | 0 / 2 | 0 / 8 | 0 / 8 |
| R24 | 1,451 / 1,427 | 38.57 | 2 / 16 | 2 / 8 | 1 / 6 | 0 / 4 |
| R46 分组 | 723 / 718 | 19.41 | 1 / 10 | 0 / 2 | 0 / 8 | 0 / 5 |
| R46 缺历史专项 | 1,067 / 1,062 | 28.70 | 0 / 11 | 0 / 4 | 0 / 4 | 0 / 5 |

**历史与信号。** 旧 FY 短时残差支持不足两帧 250 格、至少两帧 189 格。直接按可用的原始温度对数量 `lag_count` 划分则为 249、190 格。其中一格有两帧可用温度对，但只有一帧局部残差历史。至少 1 天、至少 3 天多日背景分别覆盖 435、377 格，旧 C07−C13 环带反差余量超过 1 K 的仅 12 格。Hole3 关闭短时历史后的 Z_R 超过 2、3 的分别为 9、2 格。R24 同格命中的两格均只有一帧短时历史，均来自 2024-03-26 18:00 UTC。分组分支唯一命中的一格有三帧历史，缺历史专项仍为 0 / 439。

与 205,022 个目录背景格比较，孤立组与背景的 Z_R 中位数分别为 0.083、−0.009，5%–95% 范围分别为 [−1.309, 1.479]、[−1.425, 1.401]。多日 Z 中位数为 0.138、0，缺失多日背景时记 0。两信号的 ROC-AUC 为 0.5315、0.5320，PR-AUC 为 0.2433%、0.2446%，参考占比为 0.2137%。两组信号大幅重叠。所有共同域格参与排序时，Z_R 在 494 和 2,470 个名额下分别命中 2 和 9 格，对应一格范围内命中 12 和 49 格。5 倍负担下最高同格召回仍仅 9 / 439（2.05%）。这限定了已测信号和预算下的实际表现，不能据此推断传感器的理论探测极限。

**告警量与定位。** 各列按全体共同域分数取前 K 格，单元格为同格 / 一格内命中数，均除以 439 得召回率。最后两列单独比较孤立参考与目录背景，PR-AUC 按并列分数分组后用梯形法积分。将其余所有共同域格都作为负类的结果见分离度表 `full_*` 列。预算模型的分数排名不包含固定发报时的预留名额操作。

| 排名依据 | 247 | 494 | 741 | 988 | 1,482 | 2,470 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| residual、subpixel | 0 / 4 | 0 / 8 | 0 / 10 | 0 / 14 | 0 / 19 | 3 / 30 | 0.3032% | 0.6028 |
| budget | 0 / 4 | 0 / 8 | 0 / 10 | 0 / 14 | 0 / 20 | 0 / 32 | 0.2921% | 0.5856 |
| R24 | 0 / 2 | 1 / 6 | 2 / 10 | 2 / 13 | 2 / 18 | 3 / 28 | 0.2628% | 0.5672 |
| R46 分组 | 0 / 2 | 0 / 8 | 1 / 10 | 2 / 12 | 5 / 17 | 8 / 22 | 0.2151% | 0.4692 |
| R46 缺历史专项 | 0 / 2 | 0 / 4 | 0 / 7 | 0 / 11 | 2 / 12 | 5 / 19 | 0.1908% | 0.4411 |
| R41 夜间单模型 | 1 / 4 | 1 / 7 | 2 / 8 | 2 / 9 | 4 / 15 | 8 / 21 | 0.2349% | 0.5208 |
| Hole3 关闭短时历史的 Z_R | 1 / 3 | 2 / 12 | 2 / 16 | 2 / 20 | 2 / 27 | 9 / 49 | 0.2433% | 0.5315 |
| 多日 Z | 1 / 3 | 2 / 9 | 3 / 12 | 4 / 20 | 5 / 26 | 8 / 38 | 0.2446% | 0.5320 |

### 原始影像核验与复现

用[正式推理入口](src/module1/temporal_inference.py)逐景执行 `--experiment fire-2km --coverage-mode subpixel`，分别测试自动多日计算和显式 `--multiday`。在 G 盘临时目录只为登记的 2024 年 L1、CLM 和定位表建立硬链接，避免目录扫描进入其他日期。两景各 10 个先验时次的来源摘要一致。输出栅格仅存告警分数，另在写入前比对全部有效分数。两景共 32,768 格掩膜、25,548 个有效分数和 712 个告警分数完全一致，最大绝对差为 0。临时目录已清理。

| UTC 扫描 | 登记窗 | 核心行、列、高、宽 | 有效格 | 告警 |
|---|---|---|---:|---:|
| 2024-03-27 05:45 | NOAA-20_day_220 | 1536 2304 128 128 | 11,916 | 520 |
| 2024-03-25 19:00 | NOAA-20_night_284 | 1664 2304 128 128 | 13,632 | 192 |

在 PowerShell 中使用以下环境。已有回执时默认按哈希核验，`--raw` 可重新运行两景的两种真实 CLI 并逐格校验。制图单独读取表格，输出 600 DPI PNG。[新增封存及完整性测试](tests/module1/test_subpixel_model.py)已纳入 Module 1 全套测试，共 360 项通过、130 个子测试通过，0 跳过、0 取消选择、0 失败，另有 2 条依赖弃用警告。

```powershell
$root='D:\playground\jobs\2026-12\J-20261203-001-fy4b-fire-detection'
Set-Location -LiteralPath $root
$py='D:\playground\tmp\fy4-stage5-runtime\Scripts\python.exe'
$env:PYTHONPATH="$root\src;D:\playground\tmp\fy4-stage5-runtime\Lib\site-packages;D:\playground\tmp\fy4-gee-runtime\Lib\site-packages;D:\playground\jobs\2026-07\J-20260729-001-high-elevation-fire-analysis\.venv\Lib\site-packages"
$env:PYTHONUTF8=$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:NUMEXPR_MAX_THREADS='1'
& $py -B -u -m module3.subpixel_eval
& $py -B -u -m module3.subpixel_eval --raw
& $py -B -m module3.subpixel_figures
& $py -B -m pytest -p no:cacheprovider -q -ra tests/module1
```

## 控制告警数量的孤立极弱火试验

[同额对照图](results/module3/coverage/budget/comparison.png) · [分区总表](results/module3/coverage/budget/comparison.csv) · [全部评价指标](results/module3/coverage/budget/summary.csv) · [逐窗口负担](results/module3/coverage/budget/burden.csv) · [夜间位置核查](results/module3/coverage/budget/night_offsets.csv)

**结论。** 34 次训练、2,835 个提升步后，1 次昼夜组合达到开发集更新条件，联合分从 0.17211513 升至 0.17803535，增量 0.00592022。330 个登记窗口的原生告警数逐窗相同。空间留出区夜间仍为 0/439。历史回顾的整体联合分和全部火点 F1 均有回落，因此继续推荐上轮 `residual`，新 `budget` 仅供研究。`selection.json` 的 accepted 表示开发集通过。没有根据回顾表现更换权重、阈值、容差或选型，也没有访问封存 FINAL。

| 评价口径 | 原 residual | 本次 budget | 变化 |
|---|---:|---:|---:|
| 开发集昼夜等权 J | 0.172115 | 0.178035 | +0.005920 |
| 开发集合并格次全部火点 F1 | 0.338550 | 0.342810 | +0.004260 |
| 2024 年三月昼夜等权 J | 0.119562 | 0.118035 | −0.001527 |
| 2024 年三月全部火点 F1 | 0.164569 | 0.161213 | −0.003355 |
| 2024 年三月极弱火同格 / 3,986 | 482 | 480 | −2 |
| 2024 年三月孤立极弱火同格 / 1,578 | 67 | 66 | −1 |
| 其中空间留出夜间孤立极弱火 / 439 | 0 | 0 | 0 |
| 2026 年 18 窗昼夜等权 J | 0.076096 | 0.072793 | −0.003303 |
| 2026 年 18 窗全部火点 F1 | 0.116860 | 0.113292 | −0.003568 |
| 2026 年 18 窗极弱火同格 / 214 | 13 | 12 | −1 |
| 2026 年 18 窗孤立极弱火同格 / 86 | 1 | 1 | 0 |

### 空间留出夜间的 439 个漏检格次

同一扫描、相同时相跨窗口合并 VIIRS 参考。0 < FRP < 3 MW 且 5×5 邻域内只有一个 0 < FRP < 10 MW 参考（含自身）定义为孤立极弱火。它描述目录中的局部稀疏性，不能推断燃烧面积。37 个空间留出夜间窗口原生告警总数为 503，裁到共同域有 494 个。全部火点同格 75 → 76，极弱火 32 → 32 / 959。普通及专项模型均未命中孤立组。

- 仅 8 / 439 落在旧模型零告警窗口，431 格所在的窗口有名额。逐窗口求孤立参考数与名额的较小值再求和，即使理想重排最多也只有 333 / 439。此上限假定优先命中孤立组，不能作为算法成绩。固定上限限制了召回，但不能单独解释零命中。
- 放宽为同次扫描行列各差不超过一格的一对一配对，新旧方案均为 8 / 439，专项对照 7 / 439。邻格计算使用全体登记共同域内同扫描告警，仅作位置诊断。不能替代同格主结果。
- 留出区不足两帧有效历史为 250 / 439（56.9%），其他区域 35 / 681（5.1%）。留出区仅 12 / 439（2.7%）的局地 C07−C13 反差余量超过 1 K，其他区域为 94 / 681（13.8%）。余量取现有 FY 特征第 13 号通道乘 3，外环 11×11 排除中心 3×3，少于 8 个有效邻居时记 0。189 个非正余量格包含这种缺支持情况。各诊断组可能重叠，不代表因果关系。
- 2024 年三月 312 窗原生告警总数均为 11,474，裁到共同域后为 10,992 → 10,986。孤立极弱火夜间 55 → 57 / 1,120，白天 12 → 9 / 458。全部火点命中 1,791 → 1,754。按 10 个 UTC 日、种子 19、10,000 次配对自助重采样，等权 J 差的描述性 95% 区间为 −0.002999 至 +0.000211，全部火点 F1 差为 −0.005878 至 −0.000779。2026 年复核单用原生有效域，两法均发 1,122 格。两年均为历史资料，不能视为独立盲测。[日期](results/module3/coverage/budget/daily.csv) · [配对变化](results/module3/coverage/budget/paired.csv) · [差值区间](results/module3/coverage/budget/intervals.csv)

### 选择规则与训练

本次从已冻结的 `residual` 开始。保留 48 个拟合、14 个早停、20 个校准和 21 个开发窗口。深度学习与提升树的旧分数、名额和标签支持都按上轮核验。每个窗口每个时相先在 FY 原生有效域计算旧模型的实际告警数 K，再在同一有效域排序，最多保留 K 个，K 为零时不发报。实际原始影像入口按完整锚定核心做决策后才裁剪，任意裁剪子区内的新旧告警数可以不同。2024 年三月报告只在发报后裁到 FHS 共同域，2026 年单独使用已登记窗口原生域。FHS 名额和极轨标签均不用于实际发报。变化的是位置，旧版“等告警量”诊断使用的评价支持不能直接当成新产品的原生名额。

[模型和发报](src/module3/budget_fire.py)复用原有 122 路 FY 特征，新增 36 路中心与邻域的方向、交叉和对角线热反差、峰值相对排名、局部集中程度、四个历史时次的变化和持续性。孤立组仍以同一扫描、同一时相的 5×5 邻域中只有中心一个弱火参考且中心低于 3 MW 定义，跨相邻窗口合并，未知处和边界会影响计数。已知火点与目录背景用于拟合，未定格不参与训练。严格精确率和 F1 仍惩罚未定告警。

[主训练](src/module3/budget_train.py)比较按格分类和窗口内 NDCG 排序，后者按全部火、极弱、孤立极弱给予递增相关等级。校准集在保留总量、缩减名额和名额内预留热峰三类策略内分别选优。开发集允许将已校准的不同轮次昼夜分支配对。沿用 J = 0.4 × 全部 F1 + 0.3 × 低于 10 MW F1 + 0.3 × 低于 3 MW F1，昼夜等权平均为主指标。每轮相对上次已接受的组合至少增加 0.005，用整数计数精确判断。要求每个时相的 J、全部火点 F1、极弱火和孤立极弱火命中均不下降，合并全部火点 F1 不降，开发集两个时相原生及评价域告警数均不增。未通过的尝试不改变起点。

[主训练台账](results/module3/coverage/budget/rounds.csv)记录了候选池决策，per_trial 列为仅用当轮候选和已接受分支时的分数。第一阶段共 17 次训练、1,470 个提升步。第 2 次组合采用白天第 2 次相对特征模型，夜间第 1 次完整特征模型。白天在 K 内预留向下取整的 15% 给紧凑峰，夜间保留完整排序。按昼夜顺序，开发集原生告警保持 165、995，评价域 164、993 变为 164、992。全部火点 F1 分别从 0.216216、0.357995 提高到 0.228228、0.361032。夜间极弱火 53 → 57 / 411，孤立组仍为 7 / 142。白天极弱火仍为 0 / 21，其中孤立组 0 / 16。

[专项模型](src/module3/isolated_rank.py)仅用孤立极弱火或全部极弱火和目录背景训练，其他功率的已知正例排除。固定总数，以少部分名额测试专项替换。另完成 17 次、1,365 个提升步。未通过第二次更新门槛。另在回顾前冻结夜间开发集孤立组命中最多、同格数相同时 J 更高的一个诊断分支 S07，开发集孤立同格为 8 / 142。该对照未进入实际发报。两阶段均未限定最大训练步或轮数，每 5 步检查一次早停集，每阶段前 12 个配置后按表现调整，连续 5 轮没有合格更新后收尾。第 2 次组合后下一次开发门槛为 0.18303535。

[开发与校准表](results/module3/coverage/budget/scores.csv) · [训练曲线](results/module3/coverage/budget/curves.csv) · [专项台账](results/module3/coverage/budget/specialist_rounds.csv) · [专项开发表](results/module3/coverage/budget/specialist_scores.csv) · [冻结参数](results/module3/coverage/budget/selection.json) · [专项决策](results/module3/coverage/budget/specialist.json)

### 复现

[冻结回顾代码](src/module3/budget_review.py) · [核验记录](results/module3/coverage/budget/evaluation.json) · [训练约定](results/module3/coverage/budget/protocol.json)。沿用下文“台账与复现”的根目录、Python 和环境变量以及 `$obs` 原始影像参数。通用 E 盘未挂载，使用项目已登记的 D 盘 Python 3.12.14、XGBoost 3.5.0、RTX 3060 Ti。权重和逐格回放在本机 `results/module3/data/coverage/budget/`。原始昼夜样例核对了 36,155 个有效位置及 851 个候选的坐标和分数。模块测试通过 315 项，另通过 130 个子测试。

现有产物执行下列命令校验，不重复选型。正式推理使用 `--experiment fire-2km --coverage-mode budget`。该分支按名次发报，cutoff 留空，分数不代表概率，有预留名额时不能按输出分数单独重建告警。

```powershell
$archive='G:\01_FY卫星档案\FY4B\AGRI'
& $py -B -m module3.budget_review --root $r --archive $archive
& $py -B -m module3.f1_diagnostics --root $r --budget
& $py -B -m pytest -p no:cacheprovider -q tests/module1
```

从头重现需要未使用的两个 budget 输出位置，以及当前原始观测、旧模型和回顾档案。下面是已经执行的顺序，勿覆盖旧权重或锁。

```powershell
$store="$root\results\module3\data\coverage\budget"
& $py -B -u -m module3.budget_train --root $r --archive $archive
& $py -B -u -m module3.isolated_rank --root $r --archive $archive
& $py -B -m module1.temporal_inference @obs --coverage-mode budget --detect 2024-03-25T19:00:00Z --window 1664 2304 128 256 --output "$store\example_night"
& $py -B -m module1.temporal_inference @obs --coverage-mode budget --detect 2024-03-27T05:45:00Z --window 1536 2304 128 128 --output "$store\example_day"
& $py -B -m module3.budget_review --root $r --archive $archive
& $py -B -m module3.f1_diagnostics --root $r --budget
```

## 逐轮至少提高 0.005 的时空残差试验

[逐轮增量图](results/module3/coverage/thermal_residual/comparison.png) · [共享模型台账](results/module3/coverage/thermal_residual/rounds.csv) · [昼夜组合与后续验收](results/module3/coverage/thermal_residual/pairs.csv) · [冻结路由](results/module3/coverage/thermal_residual/phases.json) · [历史回顾](results/module3/coverage/thermal_residual/comparison.csv) · [精确率、召回率与分组计数](results/module3/coverage/thermal_residual/summary.csv)

**结论。** 27 次训练产生 1 次通过标准的模型更新。白天第 15 次与夜间第 10 次训练的组合把开发集昼夜等权联合 F1 从 0.16423235 提高到 0.17211513，增量 0.00788278。2024 年三月自主发报只提高 0.00120350，未达到 0.005。固定上轮逐窗口告警量时提高 0.00589660。2026 年登记复核窗口提高 0.01271862。新模式 `--coverage-mode residual` 作为研究选项，保留原默认及 `isolated`。不据回顾结果改变阈值。

### 逐轮验收

使用与上轮相同的 48 个拟合、14 个早停、20 个校准和 21 个开发窗口。复核数据标识、日期及原模型开发集计数后再训练。沿用 0.4 全部、0.3 弱火、0.3 极弱火的同格参考 F1 加权分 J，昼夜各占一半。设上一次通过的完整模型分数为 B，候选为 C。要求 C − B ≥ 0.005，绝对差由整型计数按分数计算。白天和夜间各自的 J、全部火点 F1、极弱火及其孤立组命中均不允许下降，合并格次的全部火点 F1 也不得下降。分母与有效域须一致。未通过的候选单列，不累计增益，也不抬高下一次的起点。每轮内的早停指标只用于保留权重，不是采纳标准。

| 开发集 | 原 isolated | 新 residual | 增量 |
|---|---:|---:|---:|
| 昼夜等权 J | 0.164232 | 0.172115 | +0.007883 |
| 昼夜等权的全部火点 F1 | 0.277208 | 0.287106 | +0.009898 |
| 合并格次的全部火点 F1 | 0.329289 | 0.338550 | +0.009261 |
| 极弱火同格 / 432 | 47 | 53 | +6 |
| 孤立极弱火同格 / 158 | 6 | 7 | +1 |

[时空残差特征](src/module3/thermal_residual.py)在原有 58 路观测特征上增加 64 路候选量，分组使用光谱与热背景、父格内部差异、过去四帧的有效历史、去中心时空异常和多尺度邻域支持。历史缺测时关闭相应的持续和突变响应。推理只依赖 FY 观测与冻结模型。每个时相的部署分为新增树模型输出加上原 isolated 分数相对其冻结阈值的余量的两倍，白天使用热场支持特征，夜间使用全部特征。完整权重和阈值见冻结路由。

1. [共享模型训练](src/module3/f1_progression.py)先比较六组特征、两组权重，再根据开发集调整高分背景权重、极弱火权重及树深。逐次仅比较当次新模型与已采纳的昼夜分支。17 次训练的最大合格方向增量为第 10 次的 0.00469366，均未达到 0.005。[校准与开发指标](results/module3/coverage/thermal_residual/scores.csv)和[学习曲线](results/module3/coverage/thermal_residual/curves.csv)记录全部候选。
2. 查看上述开发表现后，增加[跨次昼夜配对](src/module3/phase_selection.py)。只组合已经在校准集确定的分支与阈值，再按开发结果择优。第 15 次白天配第 10 次夜间通过。此步骤属于开发选型，不另算训练，存在多候选择优偏差。未使用三月回顾格次配对。
3. 接受组合后，门槛提高到 0.17711513。继续分别只用本时相拟合样本训练 5 组共 10 个专项模型，最佳候选为 0.17503604，仅增加 0.00292091，未采纳。[专项学习曲线](results/module3/coverage/thermal_residual/specialists.csv)保存各自时相的早停分数。两阶段合计 3,315 个提升步，每 5 步检查一次。连续 5 次检查未累计改善 0.001 时降低学习率，再次平台后结束单次训练。专项模型早停采用该时相对等权分数的贡献。没有固定最大树数或训练轮数，连续 5 组没有合格更新后停止。

### 冻结回顾

在相同历史样本上，用原 isolated 作为对照。每个窗口按新分数取与原模型相同名额是排序诊断，实际 residual 使用自主阈值。两种策略分开报告。同一参考格可同时属于全部、极弱和孤立极弱组。数据来自已使用的历史日期，不能解读为独立火灾数或首次盲测结果。

| 2024 年 3 月 19–28 日，312 窗口 | 原 isolated | 新排序等量 | 新 residual 自主阈值 |
|---|---:|---:|---:|
| 告警格次 | 9,450 | 9,450 | 10,992 |
| 昼夜等权 J | 0.118359 | 0.124255 | 0.119562 |
| 合并格次全部火点 F1 | 0.160799 | 0.167919 | 0.164569 |
| 全部火点同格 / 10,774 | 1,626 | 1,698 | 1,791 |
| 全部火点精确率 | 17.21% | 17.97% | 16.29% |
| 极弱火同格 / 3,986 | 429 | 458 | 482 |
| 极弱火召回率 | 10.76% | 11.49% | 12.09% |
| 孤立极弱火同格 / 1,578 | 52 | 62 | 67 |
| 孤立极弱火召回率 | 3.30% | 3.93% | 4.25% |

新自主阈值在 2024 年三月多报 1,542 格，目录背景从 4,425 增至 5,276，未定告警从 3,399 增至 3,925。孤立极弱火新命中 17 格、损失 2 格。白天 9 → 12 / 458，夜间 43 → 55 / 1,120。夜间 J 从 0.157337 降至 0.155843。按 UTC 整日配对重采样 10,000 次，等权 J 差值的描述性 95% 区间为 −0.002416 至 +0.007208。孤立极弱火召回差的区间为 +0.15 至 +2.03 个百分点。[逐日表](results/module3/coverage/thermal_residual/daily.csv) · [配对增减](results/module3/coverage/thermal_residual/paired.csv) · [区间](results/module3/coverage/thermal_residual/intervals.csv)

2024 年空间留出是 312 个窗口的子集，等权 J 从 0.045518 升至 0.052365。孤立极弱火仍为 2/576，其中夜间仍为 0/439。2026 年 3 月 22–25 日的 18 个复核窗口单独使用原生有效域，等权 J 从 0.063377 升至 0.076096，全部火点 F1 从 0.103636 升至 0.116860，告警从 1,273 降至 1,122。极弱火同格仍为 13/214，孤立组仍为 1/86。以上结果尚不能证明孤立极弱火的跨区稳定提升。

### 运行与核验

沿用下方“台账与复现”中项目的 PowerShell 变量和 Python 环境，本机 E 盘未挂载，采用已登记的 D 盘 Python 3.12.14、XGBoost 3.5.0 和 RTX 3060 Ti。研究结果在 `results/module3/coverage/thermal_residual/`，模型、逐轮记录和预测缓存仅在本机 `results/module3/data/coverage/thermal_residual/`。[复核模块](src/module3/residual_review.py)检查采纳记录和冻结资料，已有结果时不重新推理。两次原始观测示例合计 36,155 个有效位置和 851 个告警分数逐格一致。310 项模块测试和 130 个子测试通过。[核验记录](results/module3/coverage/thermal_residual/evaluation.json)

```powershell
$archive='G:\01_FY卫星档案\FY4B\AGRI'
& $py -B -m module3.residual_review --root $r --archive $archive
& $py -B -m module3.f1_diagnostics --root $r --residual
& $py -B -m pytest -p no:cacheprovider -q tests/module1
```

从头复现须保留旧模型和登记资料，使用未占用的 thermal_residual 产物位置。首次运行顺序如下。后续只做推理时，使用相同模式和新的输出路径。

```powershell
$store="$root\results\module3\data\coverage\thermal_residual"
& $py -B -u -m module3.f1_progression --root $r --archive $archive
& $py -B -u -m module3.phase_selection --root $r --archive $archive
& $py -B -m module1.temporal_inference @obs --coverage-mode residual --detect 2024-03-27T05:45:00Z --window 1536 2304 128 128 --output "$store\example_day"
& $py -B -m module1.temporal_inference @obs --coverage-mode residual --detect 2024-03-25T19:00:00Z --window 1664 2304 128 256 --output "$store\example_night"
& $py -B -m module3.residual_review --root $r --archive $archive
& $py -B -m module3.f1_diagnostics --root $r --residual
```

## 孤立极弱火与全部火点的联合优化

[600 dpi 对照图](results/module3/coverage/isolated/comparison.png) · [主对照表](results/module3/coverage/isolated/comparison.csv) · [分组完整指标](results/module3/coverage/isolated/summary.csv) · [逐格增减](results/module3/coverage/isolated/paired.csv) · [逐日计数](results/module3/coverage/isolated/daily.csv) · [日期配对区间](results/module3/coverage/isolated/intervals.csv)

**本次结论。** 以原 `--coverage-mode f1` 为对照，新分支 `--coverage-mode isolated` 在 2024 年三月登记窗口中净增 12 个孤立极弱火参考格次、91 个极弱火参考格次、148 个全部火点参考格次，少筛查 523 格。三组互相包含，不能相加。净增主要来自夜间。空间留出夜间仍为 0/439，2026 年孤立组保持 1/86，现有证据不支持跨区域稳定突破。新模式是可选的全部火点候选产品，输出不限定于小火。保留原生默认与此前所有工作点。

### 主结果和限制

沿用下节的同次扫描、原生 2 km 同格关联和 40% 全部、30% 低于 10 MW、30% 低于 3 MW 的联合分 J。目标为 1。极弱火为 0 < FRP < 3 MW，其中“孤立”表示同一时相和扫描、在评价支持内跨窗口合并的 5×5 邻域中仅中心一个 0 < FRP < 10 MW 参考。强火不计入邻居数。这是参考目录中的局部稀疏性，不能据此推断真实火场面积。缺测、窗口边界和跨传感器观测差异仍影响此标签。VIIRS 参考为弱监督和关联评价依据，推理时未输入参考位置、密度、FRP 或 FHS 告警数。

**2024 年 3 月 19–28 日。** 312 个已登记窗口、991,660 个共同域有效格次。分组计数按昼夜合并计算，等权联合分对昼夜分别求 J 再平均。等量列使用新分数、逐窗口保留上轮自主告警数，零名额仍为零，只作排序诊断。

| 指标 | 旧 f1 | 新排序等量 | 新 isolated 自主阈值 |
|---|---:|---:|---:|
| 告警格次 | 9,973 | 9,973 | 9,450 |
| 全部火点同格 / 10,774 | 1,478 | 1,645 | 1,626 |
| 全部火点精确率 | 14.82% | 16.49% | 17.21% |
| 全部火点召回率 | 13.72% | 15.27% | 15.09% |
| 全部火点 F1 | 0.1425 | 0.1586 | 0.1608 |
| 低于 10 MW 参考 F1 | 0.0959 | 0.1080 | 0.1144 |
| 极弱火同格 / 3,986 | 338 | 391 | 429 |
| 极弱火召回率 | 8.48% | 9.81% | 10.76% |
| 极弱火 F1 | 0.0527 | 0.0616 | 0.0701 |
| 孤立极弱火同格 / 1,578 | 40 | 45 | 52 |
| 孤立极弱火召回率 | 2.53% | 2.85% | 3.30% |
| 等权联合分 | 0.1041 | 0.1171 | 0.1184 |
| 合并格次 J | 0.1016 | 0.1143 | 0.1197 |

两方案都关联的孤立极弱火 33 格，新方案增 19 格、失 7 格。白天为 10 → 9 / 458，夜间为 30 → 43 / 1,120。白天全部极弱火为 27 → 24 / 861，夜间为 311 → 405 / 3,125。白天告警从 6,136 降至 4,985，夜间从 3,837 增至 4,465。固定上轮各窗口名额时，白天孤立极弱火为 11，夜间为 34。自主阈值的收益同时包含排序和告警分配的变化。目录背景从 5,440 降至 4,425，未定告警从 3,055 增至 3,399。严格指标把两类均计入未匹配数，未匹配与地面核实误报不等同。排除未定格的合并 J 为 0.1224 → 0.1492。

用同一组 UTC 日期权重进行 10,000 次配对自助重采样，种子 19。新减旧的全部火点 F1 增量为 0.0183，描述性 95% 区间 0.0114–0.0277。极弱火召回率增量为 2.28 个百分点，区间 0.92–3.82。孤立极弱火增量为 0.76 个百分点，区间 0.21–1.48。白天孤立组区间为 −1.16 至 +0.42 个百分点。仅 10 个相邻历史日期，结果不构成独立灾次检验。

**空间和时段复核。** 71 个空间留出窗口是上述 312 个窗口的子集。等权联合分 0.0388 → 0.0455，全部火点 F1 0.0599 → 0.0656，孤立极弱火仍为 2/576，夜间两法及等量诊断均为 0/439。2026 年 3 月 22–25 日共 18 个既有 holdout 窗口，单独使用原生有效域。告警 2,215 → 1,273，全部火点 F1 0.0816 → 0.1036，但同格数从 136 减至 124，整体召回率 12.14% → 11.07%。极弱火 12 → 13 / 214，孤立极弱火两法均为 1/86。两个年份分开报告。2026 年有其他日期参加训练，这批窗口也有历史使用记录，不属于完全未见年份。此次未访问封存 FINAL，未用回顾结果重新选型或调阈值。

### 两阶段训练、调整与冻结

[数据和训练约定](results/module3/coverage/isolated/protocol.json) · [双头网络台账](results/module3/coverage/isolated/rounds.csv) · [逐 epoch](results/module3/coverage/isolated/epochs.csv) · [开发记录](results/module3/coverage/isolated/development.csv) · [提升树台账](results/module3/coverage/isolated/boost_rounds.csv) · [提升树曲线](results/module3/coverage/isolated/boost_curves.csv) · [两种校准策略](results/module3/coverage/isolated/boost_development.csv) · [补检对照](results/module3/coverage/isolated/recovery.csv) · [最终选择](results/module3/coverage/isolated/decision.json) · [复核记录](results/module3/coverage/isolated/evaluation.json)

1. 保留四月和七月的原有时空划分。补入 2026 年已有开发清单，按上轮空间留出窗口与 16 格间距排除 1 个训练窗及 5 个校准窗。从余下 35 个登记训练窗中将 3 月 14、15 日共 8 窗整日留给开发，另 27 窗只参加拟合。3 月 19 日的 7 个合格校准窗参加校准。拟合、早停、校准、开发分别为 48、14、20、21 窗，日期无交叉。新增数据按 2026 原生域计，2024 仍按原拟合和评价支持计。此处两年联合用于建模和选择，时段复核分开。训练极弱火共 463 格，白天 63、夜间 400，其中孤立 27、97 格。未定格不参与梯度。
2. [孤立识别特征](src/module3/isolated_fire.py)在既有 43 路 FY 特征上增加去中心标准化热反差、邻域峰值、光学残差及历史帧一致性，共 58 路。[训练入口](src/module3/isolated_train.py)比较普通、残差和门控结构。主分支学习全部火点，辅助分支学习极弱火或孤立极弱火，其他已知火不作辅助负例。每轮重新初始化，以早停集昼夜平均 J 选权重，早停时主、辅助打分组合为 75% 和 25%。连续 8 个 epoch 未累计提高 0.001，回到最佳权重并将学习率降为 1/4，再次平台停止。18 次训练共 331 个 epoch，16 次相对起点提高至少 0.005。第 1、14 轮最佳仍为初始化，不进入候选。
3. 夜间双头候选改善了孤立命中，但开发集全部火点 F1 降至 0.2889。改用 [XGBoost 提升树](src/module3/peak_boost.py)比较完整特征、局地反差、中心证据和即时观测。共 17 轮、合计 1,470 个提升步，全部跨过 0.005 门槛。每 5 步检验早停集，连续 5 次未累计提高 0.001 时将学习率从 0.09 降至 0.025，再次平台停止。两阶段均无硬性最大轮数或最大 epoch/树数，分别先比较 12 种配置，再按当前短板调整。至少 11 个有效轮后，连续 5 个有效轮既未提升达标项目等级、也未将最佳等权 J 累计提高 0.005 即收尾。本次两阶段各有 5 个有效调整轮进入平台。各轮种子不同，结果不能单独归因于某一特征或结构。
4. 校准集比较直接最大化 J 与召回保护策略。保护策略先看全部火点 F1 不降、极弱火至少多覆盖该组的 1%、孤立极弱火额外命中这三项满足数，同等级最大化 J + 0.25 × 孤立极弱火 F1。后者按同一未匹配数计算。开发集同一时相四项不低于旧 f1 才能替换它，优先三项严格改善并保住 J。最终白天 B10 采用 35 棵树、夜间 B05 采用 30 棵树，均叠加上轮模型的阈值余量。部署阈值分别为 −0.89760661 和 −0.61125517，以 decision.json 的完整精度为准。模型打分没有概率或 FRP 单位。
5. 开发集白天全部火点 F1 0.1432 → 0.2050，21 个极弱火均未命中，其中孤立 16 个。夜间全部火点 F1 0.3121 → 0.3494，极弱火 39 → 47 / 411，孤立 5 → 6 / 142。补检检验单独使用 16 个有效辅助分支。校准时要求新增孤立命中，告警增幅不超过 25%，全部火点 F1 与 J 均不低于旧模型、相对提升树退让不超过 0.01。通过校准的 13 个昼夜组合在开发集没有一个同时增加孤立命中并满足保护条件，最终未加补检。两阶段和补检决策完成后才执行[冻结回顾](src/module3/isolated_evaluation.py)。

### 孤立分支的实际使用与复现

使用下方“台账与复现”的 PowerShell 环境和 `$obs` 变量（项目根目录、登记 FY 档案及陆地边界）。E 盘本次未挂载，沿用项目 D 盘 Python 3.12.14、PyTorch 2.11.0+cu126 和 RTX 3060 Ti，提升树使用现有 XGBoost 3.5.0。模型和逐格缓存仅在本机 `results/module3/data/coverage/isolated/`，小型结果在 `results/module3/coverage/isolated/`。保留旧 f1 权重及原覆盖锁。

```powershell
$archive='G:\01_FY卫星档案\FY4B\AGRI'
$pointStore="$root\results\module3\data\coverage\isolated"
& $py -B -m module3.isolated_evaluation --root $r --archive $archive --action review
& $py -B -m module3.f1_diagnostics --root $r --isolated
& $py -B -m pytest -p no:cacheprovider -q tests/module1
```

以上在现有结果下执行校验。原始影像推理只需将实际入口的模式设置为 `--experiment fire-2km --coverage-mode isolated`，每次提供未使用的输出目录。已登记样例与完整批量回放的 36,155 个有效格、784 个告警及分数逐格一致。测试通过 307 项及 130 个子测试。

以下展示首次完整生成的顺序，需要独立的空白 isolated 输出位置和完整的上轮基线，不能覆盖既有实验。若重训补检选择发生改变，须先核验并接入相应补检分支，当前回顾入口会拒绝不一致的补检方案。

```powershell
& $py -B -u -m module3.isolated_train --root $r --archive $archive --device cuda
& $py -B -u -m module3.peak_boost --root $r --archive $archive --device cuda
& $py -B -m module3.isolated_evaluation --root $r --archive $archive --action recover
& $py -B -m module1.temporal_inference @obs --coverage-mode isolated --detect 2024-03-27T05:45:00Z --window 1536 2304 128 128 --output "$pointStore\example_day"
& $py -B -m module1.temporal_inference @obs --coverage-mode isolated --detect 2024-03-25T19:00:00Z --window 1664 2304 128 256 --output "$pointStore\example_night"
& $py -B -m module3.isolated_evaluation --root $r --archive $archive --action review
& $py -B -m module3.f1_diagnostics --root $r --isolated
```

## 以全部火点和低功率火点的联合 F1 选型

[结果图](results/module3/coverage/f1/comparison.png) · [主对照](results/module3/coverage/f1/comparison.csv) · [告警、精确率和召回率](results/module3/coverage/f1/summary.csv) · [逐日](results/module3/coverage/f1/daily.csv) · [配对区间](results/module3/coverage/f1/paired.csv) · [逐格增减](results/module3/coverage/f1/paired_hits.csv)

**结论。** 新增的 `--coverage-mode f1` 可用于自主筛查。与按相同目标重新校准的旧模型相比，三月昼夜等权联合分从 0.0680 升至 0.1041，减少 5,980 个告警，多关联 201 个全部功率参考格次，其中低于 10 MW 净增 34 个，低于 3 MW 净减 9 个。极弱火的精确率改善，但召回率下降。按 FHS 逐核心限额时仍未超过 Monitor。保留原生默认入口。此次使用的 2024 年 3 月 19–28 日是已见日期，71 个空间留出窗口是 312 个三月窗口的子集。没有开启封存 FINAL。

### 目标与评价

以 FY-4B 同次扫描的原生 2 km 格为单位，VIIRS 合并同格参考用于弱监督和评价。功率来自匹配的 VIIRS 记录，低功率不直接代表燃烧面积小。同一火场在不同扫描中可重复计数。模型只用 FY 观测推理，在原生有效格自主发报，下表统一裁到 FHS 共同域。三组共用一张告警图。每一组的 TP 为与该组参考同格的告警，N 为该组参考总数。U 为所有没有同格匹配任何功率参考的告警，包括目录背景和未定项。匹配其他已知功率组的告警不扣该组分数。

- 精确率 = TP / (TP + U)，召回率 = TP / N，参考 F1 = 2TP / (N + TP + U)。无分母时留空。未定项不参加训练。辅助结果 `known_*` 只把目录背景计入 U。U 不能解释为经地面确认的误报。
- 同一时相的联合分 J = 0.40 × 全部参考 F1 + 0.30 × 0 < FRP < 10 MW 组 F1 + 0.30 × 0 < FRP < 3 MW 组 F1。目标为 1。各组嵌套，极弱火会影响全部三项。主结果取昼夜 J 等权平均。另将两时相格次合并后重算 J，标为 `pooled`。
- 对照 `recalibrated` 沿用旧覆盖研究白天 R12、夜间 R16 的分数，在相同四月、七月校准集按 J 选阈值，分别为 1.9553616444 和 1.6544703245。三月直接读取旧分数档案。它能区分旧工作点的影响和更换评分模型的增益。告警数量可以不同。

| 三月共同域 | 告警格次 | 白天 J | 夜间 J | 昼夜等权 | 合并格次 J | 空间留出等权 |
|---|---:|---:|---:|---:|---:|---:|
| 旧 screen | 72,895 | 0.0158 | 0.0475 | 0.0316 | 0.0458 | 0.0119 |
| 旧 limited | 8,740 | 0.0158 | 0.0811 | 0.0485 | 0.0634 | 0.0135 |
| 旧模型重校准 | 15,953 | 0.0549 | 0.0810 | 0.0680 | 0.0697 | 0.0271 |
| 本次 f1 | 9,973 | 0.0723 | 0.1359 | **0.1041** | 0.1016 | **0.0388** |

三月共同域共有 991,660 格次。新模型白天筛中 6,136 格，夜间 3,837 格。合计有 5,440 格落在目录背景，3,055 格未定。去掉未定项，合并格次 J 从旧模型重校准的 0.0803 升至 0.1224。按同一批 UTC 日做 10,000 次配对自助重采样，种子 19，每次先汇总计数再算分。新模型减重校准旧模型的等权 J 为 +0.0361，描述性 95% 区间为 +0.0229 至 +0.0453。只有 10 个相邻日期，样本有火情富集，结果不能解释为整盘、跨年份或独立灾次的检出率。

| 合并格次的参考组 | 参考格次 | 同格，旧重校准 → 新 | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|
| 全部 | 10,774 | 1,277 → 1,478 | 8.00% → 14.82% | 11.85% → 13.72% | 0.0956 → 0.1425 |
| 低于 10 MW | 8,315 | 813 → 847 | 5.25% → 9.07% | 9.78% → 10.19% | 0.0683 → 0.0959 |
| 低于 3 MW | 3,986 | 347 → 338 | 2.31% → 3.83% | 8.71% → 8.48% | 0.0365 → 0.0527 |

**极弱火。** 相比旧模型重校准，两法共有 226 格，新命中 112 格，失去 121 格。按同一扫描 5×5 窗内弱火参考数分组，计入中心。白天孤立组净减 3 格。夜间孤立组净增 2 格，2–4 格组净增 17 格，至少 5 格组净减 25 格。空间留出夜间极弱火从 33/959 降至 20/959，其中孤立组从 3/439 降至 0/439。窗口边界或缺测会影响密度，密度只用于事后诊断。相对旧宽筛查 screen，夜间弱火覆盖从 49.08% 降至 14.32%，告警从 72,467 降至 3,837，需广覆盖时仍可选用原筛查档。

**等额复核。** 另在每个核心取与 FHS 相同数量的格次，白天共 893 格、夜间共 45 格。昼夜等权 J 为旧覆盖排序 0.0164、新排序 0.0217、FHS 0.0222、Monitor 0.0246。新排序的弱火同格白天 59、夜间 10，Monitor 为 62、16。自主输出和逐核限额服务不同工作量。

### 训练与选择

[训练约定](results/module3/coverage/f1/protocol.json) · [17 轮新训练](results/module3/coverage/f1/rounds.csv) · [逐 epoch 曲线](results/module3/coverage/f1/epochs.csv) · [校准和开发结果](results/module3/coverage/f1/development.csv) · [冻结模型和精确阈值](results/module3/coverage/f1/selection.json) · [核验记录](results/module3/coverage/f1/evaluation.json)

本次编号与下方旧覆盖试验独立。复用 [原划分](results/module3/coverage/split.json) 和原有缓冲区，排除 19 个季节窗口。4 月 26–27 日和 7 月 5–6 日的 21 个拟合窗口用本次允许的 VIIRS 弱监督。原生训练支持有 891 个火点参考和 111,088 个目录背景，3,287 个未定格忽略。低于 3 MW 的训练参考白天 11 格、夜间 280 格。4 月 28 日与 7 月 7 日共 14 个早停窗口，4 月 29 日与 7 月 8 日共 13 个校准窗口，4 月 30 日与 7 月 9 日共 13 个开发窗口。训练和早停窗口不与校准、开发、三月窗口混用。

[训练入口](src/module3/f1_train.py)先比较 12 种配置，包括单帧光谱、四帧历史、多尺度热场、局部卷积、膨胀卷积、跳接和空间门控，分别检验加权交叉熵、焦点损失、可微联合 F1 和困难背景挖掘。每轮重新初始化，使用一个记录在案的种子。后续按开发集表现从当前优胜配置出发，交替针对白天和夜间最弱的 F1 分组调整正例权重、困难背景、结构或学习率。后五次都选择了加强困难背景约束。不同配置的种子不同，不能据此单独归因某一层结构或损失。

每个 epoch 遍历全部拟合窗口。按早停集每个时相能达到的最高 J 的等权平均选权重，包括训练前的 epoch 0。阈值扫描保留全部同分格，同分最优时取更高阈值。连续 8 个 epoch 未累计提高 0.001，恢复最佳权重并将学习率降至原来的 1/4，再次进入平台时结束该轮。未设置最大 epoch。相对本轮初始化至少提高 0.005 才计为有效，失败单列，不参与选择。部署阈值只在校准集选择。按开发集昼夜各自 J 选最佳配置，同分优先告警更少的配置。完成首批后，至少 11 个有效轮且连续 5 个有效轮未让择优后的等权 J 累计提高 0.005 才冻结，未设置总轮数上限。

17 次尝试全部达到相对自身起点的门槛，共 483 个 epoch，每轮 17–48 个。开发集最优组合在第 9 轮形成，白天采用第 1 轮单帧光谱网络，夜间采用第 9 轮空间门控网络和联合损失，阈值分别约 0.14253303、0.11301917。输出分数是模型原始打分，不是火灾概率。开发集昼夜 J 为 0.0907、0.2424，等权为 0.1665。所有 17 种配置在各自部署阈值下都没有覆盖白天开发集的 10 个极弱火参考。下一批优先增加此组开发支持，并在新的时间和空间样本上测试孤立小火的召回约束。三月不再用于调整这一批模型。

### 运行与核验

[模型和评价口径](src/module3/fire_f1.py) · [实际识别](src/module1/temporal_inference.py) · [冻结回顾](src/module3/f1_evaluation.py) · [配对诊断和作图](src/module3/f1_diagnostics.py)

沿用下方“台账与复现”的项目根目录、Python、PYTHONPATH、线程限制及 `$r`、`$refs`、`$obs` 定义。通用 E 盘环境在本次机器上未挂载，采用项目已有 D 盘 Python 3.12.14、PyTorch 2.11.0+cu126 和 RTX 3060 Ti。当前权重、逐轮记录、三月逐格分数及原始影像样例在本机 `results/module3/data/coverage/f1/`，不随 Git 分发。正式结果目录已有冻结记录，重复执行评价入口会核验已有结果，不重新发报。诊断入口核对相同文件，不覆盖不同内容。

```powershell
& $py -B -m module3.f1_evaluation --root $r
& $py -B -m module3.f1_diagnostics --root $r
& $py -B -m pytest -p no:cacheprovider -q tests/module1
```

从已登记原始影像做新推理时，`--output` 须指向尚未使用的目录。以下是本次已运行的两个样例。相对三月批量回放，36,155 个有效位置、847 个候选位置和分数逐格一致。模型推理无需输入 VIIRS 或官方 FHS 火点图。

```powershell
$f1store="$root\results\module3\data\coverage\f1"
& $py -B -m module1.temporal_inference @obs --coverage-mode f1 --detect 2024-03-25T19:00:00Z --window 1664 2304 128 256 --output "$f1store\example_night"
& $py -B -m module1.temporal_inference @obs --coverage-mode f1 --detect 2024-03-27T05:45:00Z --window 1536 2304 128 128 --output "$f1store\example_day"
```

从头复现须在保留旧覆盖锁、既有输入且两个 `f1/` 输出目录均未使用的环境运行。先执行 `& $py -B -u -m module3.f1_train --root $r --device cuda`，再运行上面的两个原始样例，最后依次执行评价和诊断。保留当前选择锁和旧实验。模块测试通过 302 项，含另外 130 个通过的子测试。

## 2 km 弱火识别本轮结论

[三月结果图](results/module3/coverage/confirmation.png) · [实际场景](results/module3/coverage/scenes.png) · [17 轮验证图](results/module3/coverage/overview.png) · [三月对照表](results/module3/coverage/methods.csv) · [全部阈值](results/module3/coverage/thresholds.csv) · [分组误差](results/module3/coverage/transfer.csv)

**决策。** 保留原生默认入口。已有 Monitor 是本批同域同额下同格数最高的研究候选。新增的 `--coverage-mode` 可选，用于生成待复查区域。它没有通过预定的夜间主门槛，也没有同时改善等量发报、白天背景和空间迁移。不得自动把筛查栅格作为确认火点。没有改变观测范围，没有开启封存 FINAL。

### 研究对象、比较和结果

每一次 FY‑4B 扫描的一个原生 2 km 格是一条记录。按扫描与网格合并 VIIRS，跨扫描重复出现的火点按多次观测计算，因而这里的数字不能解读为独立火灾数。VIIRS 仅用于定义参考功率分组、校准和衡量关联。FHS 是唯一业务产品对照。以每个 128 × 128 核心的 FHS 共同域有效告警数为 K，在相同支持上按分数稳定排序取 K 个。筛查另用固定阈值在 FY 原生有效域独立输出，再裁到共同域计数。目录背景是项目定义的背景掩膜，与无极轨匹配、地面核实的误报均有区别。

**2024 年 3 月 19–28 日同域同额。** 三月有 152 个夜间核心和 160 个白天核心。以下每列的分母和发报数均固定。

| 方法 | 夜间同格 / 3,967，发报 45 | 夜间目录背景 | 白天同格 / 4,348，发报 893 | 白天目录背景 |
|---|---:|---:|---:|---:|
| FHS | 12 | 11 | 55 | 116 |
| 已有 Monitor | 16 | 10 | 62 | 115 |
| 冻结新排序，夜间 R16 白天 R12 | 10 | 15 | 49 | 297 |

Monitor 夜间多 4 个关联，10 天中 4 天增加、6 天持平。白天多 7 个，4 天增加、2 天减少、4 天持平。按 UTC 日期整体交换方法与 FHS，枚举 1,024 种符号，探索性双侧 p 为 0.125、0.344，未做多重调整。Monitor 此前已在相同日期探索，不能据此宣称显著改善。新排序放宽到一格范围内一对一关联，夜间为 22 对 FHS 24，白天为 215 对 222，定位也没有明确改善。白天自主输出 430 格，落在共同域 428 格，弱火同格 27、背景 115，仅比 FHS 少 1 个背景，却损失 28 个同格。共同域三月 MODIS 仅白天 7 格、夜间 0 格，不能作为弱火确认依据。

**夜间自主筛查。** 夜间共同域 429,977 格次，目录背景 403,928。45 个名额的上限是 1.13%。2,246 个弱火格次位于 K 为零的核心，新筛查在这些核心覆盖了 1,077 个。校准百分数只是选择阈值时的设计值。

| 固定档位 | 共同域筛查数 | 其中目录背景 | 同格 / 3,967 | 覆盖 | 空间留出同格 / 1,251 | 留出覆盖 |
|---|---:|---:|---:|---:|---:|---:|
| `limited` 校准背景 1% | 8,312 | 6,604 | 528 | 13.31% | 57 | 4.56% |
| `screen` 主分析，校准覆盖 60% | 72,467 | 63,112 | 1,947 | 49.08% | 316 | 25.26% |
| 预先扫描的 65% 点 | 86,084 | 75,498 | 2,132 | 53.74% | 372 | 29.74% |
| `sensitive` 校准覆盖 70% | 103,885 | 91,826 | 2,339 | 58.96% | 428 | 34.21% |
| `broad` 校准覆盖 80% | 151,378 | 136,027 | 2,777 | 70.00% | 575 | 45.96% |

超过一半至少需要 1,984 格，主分析差 37 格。主分析原生域输出 128,321 格，裁到共同域后占有效格的 16.85%。与主分析相比，敏感档多选 31,418 个位置，增加 392 个弱火关联，约每多覆盖一格需再查 80 个位置。夜间主分析按日期重采样的描述性 95% 区间为 33.95%–60.50%，空间留出为 15.38%–34.60%。10 天内仅 2 天超过 50%。去掉 3 月 25 日后仅 40.34%。日期相邻、事件可能延续，区间无法代表跨季节、独立灾次的泛化。

### 机制、训练和消融

1. 复用已登记的 FY‑4B AGRI L1 和 CLM、陆地/行政边界及导航和质量条件。核心四周保留 16 格上下文。C07 提供原生 2 km 热信号，C13 构造背景，C08、C14 和白天四路反射率供学习模型使用。回看 15、30、45、60 分钟，缺测显式掩码，缺少历史时不补未来帧。
2. 热扰动模拟以同一观测的原版与加热版成对训练。按像元面积、背景温度、530–930 K 热源、0.35–9.99 MW 抽样和亚像元偏移估计热组分，加入不同通道的点扩散、采样偏差及突发、增长、衰减、持续四种时序。R11–R12 让两份样本共享白天反射扰动。模拟只给定注入变化，不能认定原版没有天然火源。
3. C13 超分用拟合区内 8→4 km 退化学习空间残差和历史引导，投影回父格辐射约束后用于 4→2 km 背景重建。R12 白天用该背景、1×1 通道融合、3×3 局地卷积、膨胀卷积、池化分支和跳接，取三个种子的平均分。白天阈值为 4.29679394。既有 Monitor 也有学习型 C13 路径。
4. 夜间 R16 用双三次背景。先对 C07 与背景的温差减去 11×11 外环均值，排除中心 3×3，至少 8 个有效邻居。将辐射差转成有符号热组分代理并作反双曲正弦变换得 q。对当前正异常和过去四帧可用异常求局地支持，计算 5、11、21 格窗口的均值 H，低支持区分母下限为 0.25。最终分数为 0.55q + ln(1+5H₅) + 0.70 ln(1+6H₁₁) + 0.45 ln(1+7H₂₁)。主阈值 0.63593006。这个分数没有概率或 FRP 单位。夜间胜出的是物理规则，热扰动训练与学习型超分均未进入 R16 分数。

在 21 个拟合核心的 115,266 个可用中心上抽样。14 个早停核心中 13 个有有效中心，共 102,797 个中心，每次检查同一批 1,600 对。17 轮有效实验含 5 个物理方法、11 个训练方案和 1 个复用权重的混合方法。26 次拟合合计使用 844,000 对模拟样本，含重复抽样及扩展对照，单次覆盖 20,028–35,132 个不同中心，记录拟合时间合计约 939 秒。20 次按平台期早停，6 次达到上限，后者不能视为全部收敛。R04、R13 前 240 棵树曲线一致，扩展到 600 棵没有增加验证同格数。R17 相位标记错误，单独保留，后续按 R18 纠正，未计入 17 轮。

**固定筛查量的补充诊断。** 按 R16 在各验证核心实际选出的数量给每个方法相同的名额，共 6,775 个，同格分母 713。此表检验给定各区名额后的排序能力，各方法不再分别调整阈值。配额分布取决于 R16，结论限于这组配额。此项在冻结后完成，没有据此更换模型。

| 方案 | 同格 | 目录背景 | 对应问题 |
|---|---:|---:|---|
| R01 中心热组分 | 345 | 5,405 | 单点证据 |
| R06 空间 CNN | 300 | 5,584 | 局部卷积 |
| R09 膨胀卷积与双三次背景 | 302 | 5,578 | 局地网络扩大感受野 |
| R10 同网络和学习型 C13 | 301 | 5,625 | 超分单独替换 |
| R13 600 棵提升树 | 311 | 5,492 | 提高非线性容量 |
| R14 当前空间热异常 | 397 | 4,954 | 加入热簇 |
| R15 增加历史 | 400 | 4,808 | 在 R14 上增加可用历史 |
| R16 加宽邻域并减小中心权重 | 392 | 4,642 | 牺牲部分同格以降低背景 |
| R18 加入受限网络响应及引导背景 | 383 | 4,840 | 混合效果 |

R16 相比 R01 同格增加 47 个，覆盖提升 6.59 个百分点，目录背景减少 763 个。R14 到 R15 增加 3 个同格、减少 146 个背景。R09 到 R10 原校准阈值下从 467 到 488 个同格，同时多报 2,456 个点。固定配额后少 1 个，超分对夜间识别的独立贡献尚无稳定证据。R15 在这档同格最多，R16 的背景代价最低。固定校准时先达标再按背景代价选择，保留先前决策。

### 误差解释与下一步

- 低于 3 MW 的主筛查覆盖 1,347 / 3,125，即 43.10%。3 至不足 10 MW 覆盖 600 / 842，即 71.26%。夜间云边为 765 / 1,499，内部为 1,182 / 2,468。空间留出区云边为 88 / 274，内部为 228 / 977。云边不足以解释这里的低分。
- 5×5 邻域内按同次观测的弱火参考格数分组，含中心。只使用已登记共同域内的格，缺测或窗口边界可能令邻域显得更稀疏。留出区的孤立格为 72 / 540，邻域至少 5 格为 79 / 120。孤立且低于 3 MW 为 43 / 439，即 9.79%，是后续最重要的失败组。密度来自参考目录，只用于事后诊断。
- 留出区 316 / 1,251，其他区域 1,631 / 2,716。将其他区域按留出区的 3 档密度 × 2 档功率重加权，覆盖从 60.05% 降到 56.02%，仍差 30.76 个百分点。两区历史不足 2 帧的参考占比分别为 52.52% 和 3.76%，但在留出区内，历史充足与不足只有 26.09% 和 24.51%。历史缺口与地理条件相关，不能从全域两组差值推断因果收益。
- 夜间共同域没有北方弱火参考可供评估。白天北方新排序与 FHS 同格为 9 对 7，东南亚为 40 对 48。三月 19 日白天 4 对 12。日间验证仅有 58 个弱火参考格、FHS 同格仅 1 个，选型防护对区域偏移不够敏感。
- [实际场景图](results/module3/coverage/scenes.png)中，先要求至少 30 个参考格，再从两组各选同格覆盖最接近各自汇总值的一块。上图 3 月 24 日选 2,075 格、覆盖 58 / 98。下图 3 月 22 日选 3,009 格、仅覆盖 18 / 83，筛查位置集中于东北侧，西南侧有成片遗漏。图中颜色为实际 C07 亮温、模型分数或发报状态，圆点为放大的参考位置。
- 下一轮应在新冻结的开发划分中优先检验单格弱热源与邻域热簇的分支排序，同时约束每个区域的筛查负担。用历史缺帧匹配、时间错位对照、日间热地表反例分开检验。需要新的独立时空组才能确认泛化。本批已完成冻结方案，保留未达目标的原结论，三月不再承担选型功能。

### 台账与复现

[数据切分](results/module3/coverage/split.json) · [验证结果](results/module3/coverage/ledger.csv) · [分层结果](results/module3/coverage/strata.csv) · [种子与权重散列](results/module3/coverage/seeds.csv) · [学习曲线](results/module3/coverage/curves.csv) · [固定名额诊断](results/module3/coverage/workload.csv) · [阈值扫描](results/module3/coverage/operating_points.csv) · [冻结选择](results/module3/coverage/selection.json) · [确认记录](results/module3/coverage/confirmation.json) · [逐日](results/module3/coverage/daily.csv) · [分组](results/module3/coverage/breakdown.csv) · [边界样例](results/module3/coverage/cases.csv) · [独立核对](results/module3/coverage/diagnostics.json)

每轮 JSON 保存诊断、假设、参数、时间、后续判断所需指标以及源文件散列。复核种子使用同编号 `_replicate` 记录。冻结提交为 `72c87e6`，单次确认提交为 `584eede`。权重、逐格分数和原始输入回放产品保存在本机 `results/module3/data/coverage/`，不随 Git 分发。下列命令从本项目根目录运行，仅修改当前 PowerShell 进程环境。

```powershell
$root=(Get-Location).Path
$py='D:\playground\tmp\fy4-stage5-runtime\Scripts\python.exe'
$env:PYTHONPATH="$root\src;D:\playground\tmp\fy4-stage5-runtime\Lib\site-packages;D:\playground\tmp\fy4-gee-runtime\Lib\site-packages;D:\playground\jobs\2026-07\J-20260729-001-high-elevation-fire-analysis\.venv\Lib\site-packages"
$env:PYTHONUTF8='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_MAX_THREADS='1'
$r="$root\results\module1"
$refs="$root\results\module2"
& $py -B -m module3.coverage_confirm --root $r --refs $refs --action verify
& $py -B -m module3.coverage_confirm --root $r --refs $refs --action validate
& $py -B -m module3.coverage_figure --root $r
& $py -B -m pytest -p no:cacheprovider -q tests/module1
```

从原始观测独立生成夜间 2 km 待复核栅格的样例。无需 FHS 或 VIIRS 作为推理输入。输出路径须为空缺，产品的 `fire` 编码为 1 筛中、0 已观测未筛中、255 不可用。仅筛中位置保存分数。白天样例取 2024-03-27T05:45:00Z，窗口 1536 2304 128 128。两次样例逐格核对了 36,155 个有效位置和 8,966 个告警分数，位置和分数均一致。

```powershell
$obs=@('--root',$r,'--experiment','fire-2km','--archive','G:\01_FY卫星档案\FY4B\AGRI','--drop','G:\01_FY卫星档案\初始下载','--land-zip',"$HOME\Downloads\ne_10m_land.zip",'--countries',"$HOME\Downloads\ne_10m_admin_0_countries.zip",'--region','se_asia')
& $py -B -m module1.temporal_inference @obs --coverage-mode screen --detect 2024-03-25T19:00:00Z --window 1664 2304 128 256 --output "$root\results\module3\data\coverage\recheck_night"
```

完整训练仅在另行准备的空白实验输出环境复现，使用同样的已登记中间输入。当前结果目录有防覆盖和防重复确认检查。以下顺序跳过错误 R17，使用当时保留的 17 个有效实验，历史 R17 只能按原 Git 记录审计。训练复现有随机数和硬件相关差异时须报告。下列命令展示训练顺序，不能通过删除现有锁来重跑本次确认。

```powershell
$paths=@('--root',$r,'--refs',$refs)
& $py -B -m module3.coverage_confirm @paths --action init
foreach ($i in (1..16)+@(18)) {
    $run=@('--round',$i,'--diagnosis','Replay of documented FY-only ablation','--device','cuda')
    & $py -B -u -m module3.coverage_run @paths @run
    if ($LASTEXITCODE) { throw "Round $i failed" }
    if ($i -in 9,10,12,13) {
        & $py -B -u -m module3.coverage_run @paths @run --extra
        if ($LASTEXITCODE) { throw "Replicate $i failed" }
    }
}
& $py -B -m module3.coverage_confirm @paths --action select
& $py -B -m module3.coverage_confirm @paths --action validate
```

历史单次确认入口为 `module3.coverage_confirm @paths --action confirm`。诊断使用 `module3.coverage_audit @paths --device cuda`，它仅在开发集重算各臂排序，三月直接读取分数档案和原始观测回放的 `example_night`、`example_day` 两个产品。已生成结果时用 `verify` 核对，避免重复发报。原始输入从未移入代码库。

## 低于 10 MW 的参考覆盖研究协议

**最终锁定前核查。** R17 将云边误作昼夜标记，原记录留在 603a59c，排除出选型和有效轮数。R18 修正开关，验证白天分数逐格与 R12 相同，并要求白天校准阈值和整组验证统计一致。17 轮有效验证选定夜间 R16、白天 R12。联合策略取同一组训练核拟合的背景参数。主筛查 `screen` 使用夜间校准目标 60%，另提供 `limited`、`sensitive`、`broad` 三个固定诊断档，分别对应校准背景 1% 和校准参考 70%、80%，不以确认日成绩选择阈值。三月只推理一次，按 UTC 日期进行 10,000 次整日配对自助重采样，种子 19。绝对同格关联数、共同域筛查量、原生输出量、目录背景和校准目标一起列出。

**校准与验证后、三月读取前的最后两项。** R15 夜间热簇项显著降低了筛查工作量，但其白天验证背景为 160 个；R12 三种子跳接网络的白天验证背景为 0，弱火同格为 1，与当日 FHS 同格数相同。新增 R16 检验 21 × 21 更大窗口，并降低弱热中心的光谱门槛。R17 固定 R12 三种子卷积头，夜间加入受限的学习响应，白天直接采用 R12。R17 复用权重，不计作新增训练。R01–R17 的夜间统一按原方案选型，白天按预定的无退化防护（验证白天自主背景≤FHS、同格和一格内均≥FHS），满足时先看自主同格再看一格内关联，最后选告警少和更早的臂；无满足时保留白天原生。日夜决策均在三月前锁定。只将被选定的联合策略投入一次确认；同额选点和自主筛查使用相同的相位分数，区别只在选点方式。R16 和 R17 为验证结果启发的追加研究，不再增加新臂。

**首批验证后、三月确认前补充。** R04 两个种子在 240 树时固定合成验证损失仍下降，R13 复用相同抽样，树数上限增至 600，检查前 240 棵的轨迹一致。R06–R12 夜间达到目标需 1.7 万到 2.0 万个告警，故 R14 在原物理量上加入局部热簇，R15 再检查热簇历史，不学习时空坐标。选型仍按 0.60 校准点和验证代价。另在锁定前确定保留校准目标 0.50、0.60、0.70、0.80 及校准背景 1%、5%、10% 的负担扫描，均为辅助，不能用事后有利阈值替换主结论。优先复核验证集单位背景代价最低的训练臂、同额候选和超分消融，增加第 71 号种子。若物理规则胜出，保留可部署的无训练实现和最优学习方案验证证据。

起点 `0996f16`。用户允许双轨。先复现 Monitor 和 FHS，保持 FHS 为产品对照，VIIRS 合并过境平台，同一 UTC 扫描同一 FY 原生格只计一次。主指标为同格弱火参考召回，即已选告警落到 0 < FRP < 10 MW 参考格的数量除以共同域全部此类格次，严格 >0.50。它反映跨传感器关联，极轨记录不作真值。另看邻格一对一、两档、云边、历史可用性、区域、K=0、全部功率和 MODIS 支持。目录背景非地面误报。将固定 K 与自主输出区分，后者从 FY 有效域直接发行再裁到共同域，完整报告新增告警、目录背景代价及样本偏向。

**诊断。** 现有 Monitor 重新运行通过，三月按原生 2 km 核心固定官方 K，夜间 FHS 12、Monitor 16 个同格关联，共 3,967 个参考，仅 45 个名额，其中 2,246 个参考在 K=0 的核心，最多召回 45/3967。白天 FHS 55、Monitor 62，参考 4,348、名额 893，逐核理论上限 851。超过一半的夜间参考至少需要 1,984 个位置。原阈值不能直接换算成自主发报性能。

**隔离。** 全部 2024 年登记场景有使用历史，封存 FINAL 不可访问，不能指定真正未见业务测试日。本轮新模型不读旧分类器分数，不用 FHS 或极轨坐标拟合。新模型冻结后只做一次三月回顾确认，禁止按其结果再选型或改阈值。另将三月东南亚 160 格窗口左上角行≥1904 且列≥2672 的区域锁定为空间压力测试。排除与该区域含 halo 窗口相交或间隔小于 16 格的全部季节窗口，跨昼夜一并排除，避免旧引导背景权重渗漏。只在剩余 35 个季节训练核中用 4 月 26–27 和 7 月 5–6 日拟合，4 月 28 和 7 月 7 日仅监测固定合成样本的早停损失。校准 13 核（4 月 29 和 7 月 8），验证 13 核（4 月 30 和 7 月 9），空间留出 71 核，三月全域 312 核含该子集。相邻日期同火场仍可能延续，故校准/验证不作独立证据；空间子集和训练有超一个月时间间隔。历史登记受火情富集影响，所有测试证据仍为回顾。日间弱火少，独立处理。

**门槛与选择。** 只在校准集将夜间阈值固定为能覆盖至少 60% 弱火参考的最高观测分数，白天按 FHS 目录背景总数取保守阈值。验证集以夜间召回严格超过 0.50 为门槛，满足时依次最小化每关联的目录背景数、告警数，优先简模型；若均未满足则最大化夜间召回。另报校准参考目标 0.30–0.80 的整条曲线及小预算诊断，不把放量称作同额提升。选型不按三月测试改变。白天与夜间分别列报，日间若背景和同额关联无法同时改善则不替换默认。对误差做逐日期、区域与分层诊断。主指标的日期区间按整日配对重采样。严禁以无限放量、漏掉无告警核心或单独挑有利时相来宣称达标。

**计算预算。** 本机 RTX 3060 Ti，限显存和线程。传统算法均全验证。神经网络每臂配对模拟同一批原始观测与扰动，初始 2 个种子 19/43，候选优选后增加种子 71；正式每种子最多 800 步、每步 40 对，最少 400 步，每 50 步同一固定合成验证批估计损失，连续 4 次没有 0.001 的改进则早停；若到 800 步末段显著改善则延至最多 1200 步。树模型同样使用完整的模拟样本预算，按固定迭代间隔检查并保留曲线。无参数方法记录真实运行时间、覆盖及阈值曲线，不伪造损失和参数。先以小样本做连通性检查，不计正式轮数。每一轮按校准与验证、两档、云边和区域结果决定后续方向。权重与输入索引留本机，按轮次记录散列、配置、训练耗时、实际步数、曲线和 Git 版本。

### 优先假设清单

| 优先级 | 科学假设与可证伪条件 | 成本 | 依据与预期收益 |
|---|---|---|---|
| 1 | 局地温差会受环境温度调制，先检验等效热组分单信号 | 低 | 物理模型，建立无需拟合的背景成本下限 |
| 2 | 方向、尺度和观测缺失标记可以降低边界响应 | 低 | [红外局地对比先验](https://arxiv.org/abs/2411.13260)，检验云边分组 |
| 3 | 注入后的多通道组合可由逻辑回归分离 | 低 | 可解释训练基线，检验是否只需线性判别 |
| 4 | 树模型的非线性阈值优于单一局地判据 | 中 | 表格基线，检验异质地表 |
| 5 | 两层感知器能在同特征上恢复耦合响应 | 中 | 比较模型容量和背景代价 |
| 6 | 保留单格中心的浅卷积网络可利用点扩散形态 | 中 | [Objects as Points](https://arxiv.org/abs/1904.07850)，同格与邻格分开 |
| 7 | 增加过去四帧能在有历史时抑制偶发干扰 | 中 | [静止卫星历史背景](https://www.mdpi.com/2072-4292/18/6/907)，缺测门控 |
| 8 | 对未加热与加热的同背景样本施加顺序约束能提高弱信号分离 | 中 | [排序目标](https://arxiv.org/abs/1904.06373)，不训练真实火灾概率 |
| 9 | 膨胀卷积和局部上下文可改善热源稀疏区 | 中 | [上下文调制](https://arxiv.org/abs/2009.14530)与[MSHNet](https://github.com/BIT-RuiLiu/MSHNet)，不直接移植边框指标 |
| 10 | 在训练核内重新估计受约束 C13 细节可减少背景混淆 | 中 | [任务超分](https://arxiv.org/abs/1803.11316)，同头背景替换 |
| 11 | 反射干扰与困难背景扰动能压低白天背景代价 | 中 | [FAINT](https://arxiv.org/abs/2612.09646)、[SIRST-5K](https://github.com/luy0222/SIRST-5K)，验证昼夜代价 |
| 12 | 编码器与浅层跳接能在保持局部响应时利用区域热簇 | 高 | [U-Net](https://arxiv.org/abs/1505.04597)与[公开火点数据及代码](https://github.com/pereira-gha/activefire)，仅在局地模型仍受限时试 |
| 13 | 训练功率分布、损失与背景尺度对低于 3 MW 输出的影响可能强于骨架 | 中 | 热源模拟和困难样本敏感性，按验证差异决定 |

不引入外部影像或权重。参考 [Landsat 活动火点基准](https://arxiv.org/abs/2101.03409)的光谱消融结构与[空间分组交叉验证](https://doi.org/10.1111/ecog.02881)的分区原则。可见光、红外小目标和极轨图像的原论文数值均不作为本项目对照。

## 热扰动模拟学习与超分通路核查

[本轮研究说明](results/module3/perturbation_review.md) · [三轮主分支图](results/module3/perturbation_associations.png) · [日夜分目标检验](results/module3/perturbation_monitor_objectives.csv) · [配对逐格记录](results/module3/perturbation_monitor_pairs.csv)

三轮预设主分支和事后补充 `--thermal-mode monitor` 都让 C13 学习型 4→2 km 背景进入实际打分。三月探索性 Monitor 对 FHS 的夜间弱火同格为 6 对 5、10 对 7，低于 3 MW 两组持平。白天目录背景分别为 52 对 49、63 对 67。四个目标均未显著，保持原生默认。按 UTC 日期整日换标、逐方法四组 Holm 校正。没有新增独立日期或读取封存材料。本次训练只用已有 2024 年季节训练核及登记历史，计数只在 FHS 共同域逐核等额进行。

## 热扰动模拟学习与日间背景控制预案

**补充运行选项。** 看过三轮后，夜间固定第三轮 `spatial`（两代扰动头的秩按 60∶40 组合），白天在原有投票上只给予经减反射干预仍有热响应的位置有限权重，保留不做减反射与只限制不稳定点的对照。固定参数后重新与 FHS 做计数配对，不再重训或反复选权重。该补充不是独立验收。

**第三轮机制检验与交付。** 两轮结果已见。夜间根据最近四次观测的可用程度，在即时热响应和已有的模拟序列响应之间连续分配权重，不使用地区、平台、日期或极轨位置作开关。白天以扩大到 11 × 11 的去中心热簇、反射残差与真实热扰动响应抑制孤立亮点，同时列出取消邻域修正和取消反射修正的敏感性。主方法和同头 C13 背景替换均按全部四个场景对 FHS 配对。三轮均使用同一批已见日，只作探索；没有独立检验时不更换默认。

**第二轮融合。** 已见第一轮结果。夜间同时使用新模拟头的瞬时、时序及干扰训练信号，保留少量同域 C07 热峰名次。白天从可见光和短波红外估计超出环带的反射干扰，使用中心以外的热异常支持与局地峰值。固定较强聚集约束、仅反射抑制等机制对照。主分支采用学习型 C13 重建，另列固定检测头的父格和双三次对照。按相同 UTC 日及同域同 K，只与 FHS 计数配对。第二轮属于事后探索。

在 `b82a53f` 的计数约定下继续。只和同域、逐核心同名额的 FHS 配对；VIIRS、MODIS 分列为跨传感器参考，不生成分类真值或计算比率型检出指标。只用登记的 48 个季节训练核心和此前可用的 FY 观测拟合热源模拟，四、七月 32 个非训练核心只作分期描述，三月 312 个已见核心只作回顾。前期锁和原生默认保持原状。

本轮两个优先问题分别是夜间 0 < FRP < 10 MW 参考同格关联增量及白天目录背景告警减少量。按 UTC 整日换标，双侧精确检验、四组 Holm 校正，正向单侧作补充。仍单列原四组弱火净差。四个主目标的每一个都要求有利方向且校正后 p < 0.05，白天另核查弱火关联不能减少。不以时次或像元代替独立日期。两个夜间在现有逐核名额下各至多六个可正增日，四组共同显著的理论限制仍在，不能把迭代视作新增证据。

先锁定物理模拟与检测头。用随地理位置变化的面积近似、像元积分的非圆热源、前四帧真实亮温与残差扰动，分开模拟点火、持续和衰减。重点覆盖低于 3 MW 的参数区间。检测头随机接触 C13 父格、守恒双三次和学习型超分背景，三路同头分别与 FHS 配对。白天检验有效邻格的独立热支持与光学反射抑制，夜间直接以模拟学习为主要信号。预先保留未加邻格项和未加时间项的计算路径，所有臂单独列报。任何看过回放后提出的补充组合明确标作探索。

## FHS 关联计数结论

[三轮研究说明](results/module3/fhs_review.md) · [独有关联图](results/module3/fhs_associations.png) · [配对逐格清单](results/module3/fhs_diurnal_pairs.csv) · [UTC 日配对检验](results/module3/fhs_diurnal_effects.csv)

探索组合采用白天 Adaptive、夜间 Unmixed。与 FHS 同域同额配对，三月 S-NPP 昼、NOAA-20 昼、S-NPP 夜、NOAA-20 夜的弱火同格关联净差为 +9、+3、+1、+4。两夜的净增均在 3–10 MW。组合在查看分支结果后提出，四组均未显著，季节校准与开发均持平。各夜最多六个日期可改善，按 UTC 整日换标的双侧检验与四组 Holm 校正，当前样本不能支持四组同时显著。单景开关为 `--association-mode diurnal`，默认不变，未动封存材料。

## 仅与 FHS 配对的关联计数试验预案

**补充模拟试验。** 方向与光谱两轮三月数据已见。另取仅限 2024 年季节训练区的 FY 观测做成对实验，在相同背景中注入受控热源，不读取极轨点、FHS 或目录背景来定义训练样本。模拟强度范围限于低于 10 MW 的热扰动场景，不能解释为地面火强。预定第三轮主方法为原有自适应评分与时序注入头的 85∶15 组合，另列物理注入头单独使用、单帧融合与增强权重。只比较各自与 FHS 的计数和差值。成绩不能作为新日期验收。

从 `e20c016` 继续。已有 2024 年三月窗口用于回顾，4 月和 7 月季节校准、开发日作分期描述。仅限有 FHS 的登记共同域，每个核心与 FHS 发出完全相同数量的告警。计数试验排除训练窗口；没有同场 FHS 的 2026 年材料不计入结果。参考点不作为真值，不给算法贴对错标签，不计算召回率、精度、准确率、F1 或其变体，不引入第三个比较对象。FHS 位置仅供核验，评分只接收 FY 观测和共同域、名额。保留既有模型和默认，新增分支不使用极轨位置训练。

主观察量为研究方法独有的 0 < FRP < 10 MW 参考同格关联数减去 FHS 独有关联数。S-NPP、NOAA-20 昼夜分列。补充两档弱火、云边、同扫描一格内一对一、全部功率、目录背景及单列 MODIS 关联数。无参考留空。UTC 日期整体交换两方标识，穷举双侧配对检验，单侧列为方向敏感性；每个方法对四组作 Holm 校正，另列逐日剔除。日期已用，校正不能消除探索和选择影响。若每组都要正增且四组双侧校正 p < 0.05，现有两夜各最多六个可改善日期，即使每日达到标签条件上限也不能同时通过。禁止拆日、改变分母或扩大容差来制造显著性。

先固定规则再回放。第一轮以弱火专用头和六路分数为输入，加入不同尺度与方向的热反差以及有效历史的持续或近期突增支持，另列各自关闭的对照。第二轮引入同域光学相似背景、分裂窗漂移及双中红外支持，检验不同 C13 背景及云边限制。每个分支只向 FHS 作配对，不将结果事后最优臂包装成预先选型。达到数据能分辨的范围后按实际限制报告。

## 新一轮检测与重排结论

[研究补充与 15 篇 arXiv 方法对照](results/module3/point_review.md) · [同域同额图](results/module3/point_comparison.png) · [候选点表](results/module3/point_candidates.csv)

2024 年三月的探索性 Adaptive 排序在 S-NPP 昼、NOAA-20 昼、S-NPP 夜、NOAA-20 夜分别比同域同额 FHS 多命中 9、3、1、1 个弱火。该规则在查看三月后提出，三组区间含零，白天背景告警增加。白天保留原位的 Protected 在两年原生名额夜间汇总比原生增加 15 个同格、减少 4 个一格内命中，相比前期入选方法只多 2 个同格且一格内少 19 个。收益来自名额和排序组合，新卷积点模型及任务超分未带来稳定总体优势。原生仍为默认，研究对照可选 `--point-mode protected` 或 `--point-mode adaptive`。

## 全图点检测与任务超分的重建实验预案

**最后一个白天确认对照。** 完全换位增加背景，限制一格移动又损失部分检出，故在统计前固定一次补充规则。仅在白天，对全域 35% 分数提议的新点，要求既有多功率 35% 或本轮带定位辅助的点检测器至少有一个也选入。原生点若两个辅助头都保留则不撤销，按全域 35% 分数配对换位、逐核同 K。夜间沿用稀疏工作量切换。与白天原生及不限位移对照，不再根据得分调整。此项为回顾性探索。

**追加的工作量敏感性试验。** 已见 2024 年的全域固定权重结果，以下方案均属探索。白天比较保留原生、全域 35% 排序、仅在切比雪夫一格内接受 35% 换位。夜间以 2024 年季节训练核心中非零 FHS 工作量的中位数为稀疏界线，只在该工作量下加强弱火排序至 65%，其余沿用前期固定 35% 灵敏度头。另以高工作量使用前期季节方案作对照。方法推理时只读本次 K，不能读取 FHS 位置或参考标签，真实发报由原生算法生成 K。报告所有组合和固定权重对照。原生与 FHS 预算都要报告背景和全部功率命中，不按试验后结果变更常规路线。

从本地 `1876632` 与工作区已有的月度诊断出发。此前已查看三月标签，完整域原弱火头 65% 与原投票 35% 的对照也来自当次探索。它与两轮弱火旧方案均视为已见基线。新网络不使用 FHS 位置、实际 FRP、地域、日期或未来影像作为推理特征。新拟合只接收登记的 2024 年四、七月和 2026 年三月 train，弱火正例限定 0 < FRP < 10 MW。背景须有明确的目录背景支持，强火和未定格不作为分类负例。

采用逐格热图做全有效格检测，在固定检测宽度下逐项比较单时次、时序、困难样本加权、相邻定位和任务超分。超分使用 8→4 km 代理监督与 4→2 km 可微重建，同时比较仅重建监督、联合训练以及同一联合检测头替换父格、双三次和原引导背景。原 K、FHS 共同域官方 K 保持逐核一致。另在季节校准集按原生目录背景量冻结全域阈值，检验零告警核和不同月份的背景代价。上次的 35% 灵敏度、旧选型、原生、纯 C07 和已见 65% 规则作对照。若新网络不胜出，不以等额小样本单点的获益宣称稳定。

同额的主检验为固定的全图联合检测排序。研究路由只用 2024 季节校准与开发两阶段选择，优先比较两阶段合计弱火同格、一格内和负背景数，每阶段弱火同格与一格内不得低于原生，背景不得增加。白天研究路由固定原生，另列强制开启的白天代价。2024 三月和 2026 非训练窗口从未作为本轮调权集。报告 UTC 整日配对、按日剔除、原生 K 和共同域 K，分平台列出两档弱火、背景、云边、位置、全部火点代价。2026 年无匹配 FHS，旧留出和跨期窗口都已用过。全程不访问封存 FINAL，不更换原生默认。

## 两轮专项试验的跨轮选型

首轮锁 `4e7e02a` 中夜间 `mix_guided` 在季节校准、开发分别命中 65、66 个弱火。第二轮的初始季节预检拒绝了 `9225b79` 中的合并方式。云边特征曾传入原有头，导致第一轮对照改变。其初选表作废，未产生第二轮三月结果。保留两个原锁和权重，按 `target_cloud_pairing.json` 分离输入后合并分数，逐扫描核对第一轮全部结果。第二轮 `edge_cubic` 在两阶段分别为 67、64 个弱火。两者同格总数均为 131，按预先约定的一格内弱火数 279 对 278，跨轮研究路线定为 `--target-mode selected`，白天固定原生。两轮超分主对照仍为 `mix_guided`、`edge_guided`，无论三月得分如何，不再改路线或加第三轮。此次修正发生在第二轮三月计分之前。第一轮三月已回放，全部属于回顾。

## 仅 0 < FRP < 10 MW 的两轮试验预案

从 `23a8dc8` 起只做两轮，旧锁和原生默认保留。仅使用已登记的 392 个核心，训练六天的同格 0–3、3–10 MW 正例与有目录支持的背景。FRP 等于 3 MW 进第二档，等于或高于 10 MW 以及未定格都不参与新模型拟合。原生六路与旧 35% 分支仅作冻结基线或明确标注的旧分数先验。只按夜间弱火检出进行方法选择。

1. 第一轮用原生 2 km C07 与 C13 局地背景估计等效热组分，扩展原生六路前 8K 并集。预定主分支为热组分加短时历史，学习分数占 35%。分别关闭新增候选、热组分和直接时间输入，在父格、守恒双三次和历史引导 C13 下固定同一检测头、候选池和 K。另列偏重弱火排序的灵敏度及冻结旧分数的混合对照。
2. 第二轮在第一轮基础上引入云边的局地稳健背景，按同样口径对照。比较仅在云边启用和全域启用，检查低温背景干扰和固定候选池下超分的贡献。不因三月结果调整训练日期、峰值参数、样本或增加回合。
3. 每轮先拟合与锁定，再回放三月。按逐核心原生 K 及 FHS 同域同 K 分开统计。夜间方法准入要求季节校准与开发两个阶段分别满足弱火总同格、一格内不降、目录背景不增。按两阶段合并的弱火同格、一格内和负背景数依次排序，允许回退至原生。新增候选覆盖率只作诊断。白天研究产品固定原生，另测强制开启的弱火定位代价。宣布稳定改进还要求两平台弱火同格改善、两档不降、背景不增、弱火邻格不退、逐日剔除和整日配对 95% 区间下限均正。超分还需同头优于双三次。未通过则保持原生，探索臂与季节选型分开报告。历史窗口不提供独立验收。

## Module 3 弱火试验结论

四次锁定试验的[分档结果与复现入口](results/module3/README.md)和[逐项判据](results/module3/weak_summary.json)已归档。三月夜间在原生名额下，首轮 20% 主对照、双头历史确认、持续火点保护、35% 灵敏度分支的弱火变化分别为 +1 / +1、+2 / +2、−2 / +1、+3 / +7，顺序为 S-NPP / NOAA-20。35% 相对同权重双三次为 +1 / 0。开发日、两种平台、两档 FRP、邻格及按日稳定性要求未同时满足。原生默认和旧锁保留，研究开关仅用于复算。已见日期不承担独立验收。

## 弱火识别与超分稳定性试验预案

**补齐 35% 权重的对照。** 首轮已锁的灵敏度分支 strong 在三月夜间相对原生 +3、+7，但季节开发日 −1。明确将此作为追加假设，在回放前固定 35% 弱火排序，保持同头、同名额，替换父格、双三次、空间与历史引导背景。额外测试同权重的双头历史确认和放开到全部有效格，两组纯学习排序（100%）单独诊断候选覆盖。逐核核对 strong，沿用前三轮评价，禁止用三月重新选型。

**追加的持续火点保护试验。** 第二轮夜间两组弱火均净增 2 格次，但 S-NPP 的 3–10 MW 仍丢失 2 格次。再锁一次，仅用过去四次有效 C07 异常大于 1 K 的次数。主规则对原位至少两次热异常或无观测的点不作撤销，余下名额优先给历史次数多、最近一次有效异常较强的换入点。另试仅允许比待撤点多至少一次热异常的交换。同样比较父格、双三次、空间与时间引导背景，展示昼夜结果，不做三月选型。前三轮采用相同回顾窗口，均不新增独立证据。

**追加的换点试验。** 首轮三月弱火分档已有一增一减，以下只作回顾性探索。在再次运行前冻结全表，无三月选型。保留原生每核心 K 及 20% 混合比例。二分类与弱火优先头都选中才换入，两头都排除才换出，先换两者中较差得分仍高的候选，先撤较好得分仍低的告警。以换入格过去四帧至少一次有效 C07 异常 >1 K 为主附加条件，另列去掉条件、只允许与原位相邻互换、两条件并用。各用父格、双三次、空间、时间引导四种 C13，逐次验证原生与首轮弱火优先结果。按首轮同一检出和稳定性要求判断，不改变首轮主要假设和默认路径。

以 `afadcbd` 为历史回顾基线。原始观测、火点 FINAL 和旧锁均保持原状。仅采用已登记 2024 年 4 月 26–28 日及 7 月 5–7 日的 48 个核心拟合。4 月 29 日和 7 月 8 日校准，4 月 30 日和 7 月 9 日开发，各 16 个核心。所有模型和选择规则在此次三月计分前锁定。三月 312 个窗口有既往使用史，独立推广验收另列。

1. 面向弱火的全有效格学习。按同平台同分钟 FRP 将 VIIRS 正例拆成 (0,3)、[3,10)、[10,∞) MW，另设目录背景类。忽略未定标签。比较单时次、短时历史、二分类、多类等代价和弱火优先。名次修正保持既有六路前 8K 并集和逐核心 K，预定主对照为学习排序占 20% 的时空多类弱火优先版。用校准、开发日选择的保守路线与固定消融分开。
2. 空间与历史引导的 C13 辐射超分。用训练日合成 8→4 km，迁移到 4→2 km，保留原生 2 km C07。固定同一检测头，只替换 C13 的父格、守恒双三次、冻结 EDSR、任务 EDSR、空间估计、历史引导估计。先对比同等历史输入，再单列无检测历史的对照。按同一登记扫描范围，另在原先锁定的 85∶15 重分配方案上做敏感性分析。
3. 逐核心原生 K 为主，另按官方共同域的 FHS K，S-NPP 和 NOAA-20 分开，MODIS 单列。报告新增与丢失、两档弱火、同格、一格内、目录背景、白天定位和 UTC 整日配对区间。夜间同额相对原生增加弱火、两档均不退、全部同格和一格内不降、背景不增，且能在校准开发日期保持，才考虑改变默认。声称超分稳定增益还需固定头相对父格和双三次在两过境组方向一致，去掉任意一天仍有增益且弱火召回差的日期区间下界为正。未达到的条件和不确定性逐项披露。禁止按三月事后挑选最优配置替代预定结果。

## 全有效域火点检测与论文复核预案

本轮已完成，见[研究稿](results/module3/article.html)、[全网格评价与复现](results/module3/README.md)和[同扫描名额下的配对图](results/module3/paired_effects.png)。该图仅比较已登记范围，交叉方案作为探索记录。

追加探索。重分配试验中，85% 旧六路标准化截尾分数与 15% 位置树分数的混合仅用于分配名额、保留原生投票，三月四组同格均小幅增加。因为此观察来自已见窗口，将该方案视为探索，单独复核校准和开发日期，并在冻结第三轮中间特征头上做固定与重分配名额的 2×2 对照。四个组合都保留当前扫描相同总量、有效域和参考。不重新选择权重或改默认入口。

已按 `eb0cd9d` 登记、`20874c7` 锁定、`c1ad146` 回顾。首轮发现，保持逐核心名额时，开放全域后新换入位置的同格命中较少。追加以下探索以区分名额分布与排序。只在同一扫描已登记的所有核心之间调配名额，保持该扫描总数不变。用同一已锁定的六路标准化截尾均值、等权混合、弱混合、时序树分数，分别比较逐核取前 K、跨核心取前 K、仅重分名额再用原生投票选点。保留原生和 FHS 两种名额，不重新拟合。报告移入原零名额核心和新增/丢失、目录背景、整日配对、代理簇效果。此探索依赖已登记的范围，不能当作完整扫描或独立业务结果。

以 `8f4fb91` 为已有回顾基线。上轮三月数据已见，继续限定原登记日期，不将三月作为独立验证。增加一次从全部有效格直接学习火点得分的实验。白天、夜间分开，在 2024 年 4 月 26–28 日和 7 月 5–7 日训练，4 月 29 日、7 月 8 日校准，4 月 30 日、7 月 9 日开发，锁定后再计算三月 19–28 日。新训练不使用 FHS 或极轨位置作预测特征。

1. 比较单时次空间光谱、增加前四时次异常和缺测标记、加入相邻位置竞争，以及与已有六路稳健评分的等尺度组合。预定重点比较时序相对单景、组合相对六路。对同一得分分别开放所有有效格和限制原前 8K 并集，保持每个核心的相同 K 与参考分母。原生名额与 FHS 名额分别计分。
2. 独立增加无 K 的自主发报试验。在两个校准日合并的原生有效域，用原生投票在目录背景的告警数量作为每种新方法各自的校准上限。分昼夜锁定严格大于的阈值，开发日复核负担和检出，三月不得调整阈值。将同样的自主输出裁到官方共同域，另与真实 FHS 比较，明确两者告警数可能不同。无效核心与有效但零名额核心分开。
3. 同格、弱火、一格内和配对位置距离保持原口径，分星、分昼夜，另列高置信 MODIS、时差、火辐射功率、空白控制和区域。补报按日期配对波动、逐日剔除、代理火场簇与告警中未定类别。无地面全标签，不把目录背景当真实误报，不因三月某一子组增益切换默认。

## 端到端识别试验预案

三轮已完成。见[联合训练结果与部署选项](results/module3/README.md#端到端联合训练与最终识别精度)。三月仅作回顾，按校准及开发日的条件保留原生默认。

以 `ed2fc64` 为起点，保持最终 FY-4B 原生 2 km 网格、既有检测默认、投票锁和数据角色。只用已计分窗口。2024 年 4 月 26–28 日、7 月 5–7 日共 48 个核心训练，4 月 29 日和 7 月 8 日共 16 核心校准，4 月 30 日和 7 月 9 日共 16 核心开发。冻结权重、选择规则和开关后再回顾三月 312 个核心。无独立推广推断，不增加数据，不触及火点 FINAL。

1. 保留已有六路提议、每路前 8K 去重并集和逐核心 K。以原生分数为跳连，学习可微的最终 2 km 火点分数。C13 粗辐射进入同一个冻结初始化的 EDSR 主干，再经父格守恒、亮温查表和同构检测头。直接将火点分类与相邻位置竞争损失反传到超分网络。记录检测项单独产生的梯度、骨干参数更新和合成 8→4 km 重建误差。K 和离散取前 K 不参与求导。
2. 固定相同检测头初始化、训练日、批次顺序、名额、有效域和评价。对照父格直接复制、双三次、冻结 EDSR、检测梯度切断且只以重建更新 EDSR、完整联合、去重建、去弱火加权、去邻域定位项。另外用同一联合检测头替换背景，区分排序、重建和联合训练贡献。开发与校准不采用 FHS 告警位置。主实验先报告固定强度，再单列保守选择，保留原生回退。
3. 主看原生 K 下昼夜同格、夜间 FRP<10 MW、白天一格内一对一与共同匹配距离。两种过境分开，另按官方共同域同 K 与 FHS 比，MODIS 单列。统计目录背景、换入和丢失、按 UTC 日期配对区间。只有同等负担且能跨原有分区和过境保持识别改善，才推荐替换原生。额外试验按探索处理，不能用三月择优替换锁定结论。

### 第二轮固定名额目标

首轮校准日和开发日中，联合训练与切断梯度的对照几乎给出相同决策。第二轮检验训练目标是否与实际前 K 名取舍不够一致。固定初始模型、候选、批次顺序、训练轮次和物理约束，用软分配在每个非空核心保持入选权重合计 K。用按 K 归一化的弱火、同格收益和目录背景代价替代局部竞争项，保留分类与重建。重复父格复制、双三次、冻结、断梯度、联合五种路径。与首轮去定位项对照分离新增名额损失的效果。按同一校准和开发规则选型，先锁后回放；第二轮为探索分析。

### 第三轮中间特征检查

第二轮同额联合训练两组夜间弱火各多命中一个，双三次和冻结臂相同，白天同格下降。第三轮检验只把 C13 亮温传给检测器是否限制了检测增益。保持首轮训练目标、初始化、候选和数据分区，用有界支路把 C13 输出卷积前的 64 通道细格特征接入原检测头。比较冻结、切断梯度、联合更新，以及固定联合头去掉特征或换回冻结网络。首轮不加特征的联合模型是匹配的亮温对照。仍以同格、弱火和目录背景为判据，另查邻格和位置，不将三月用作该轮选型日期。

另检查首轮输出压缩。三月原生有效域内，日间 67.3%、夜间 64.2% 的首轮修正绝对值超过 1.45，已接近 1.5 上界。第三轮在有界非线性之前按有效窗移除共同偏移，保留仅做中心化的温度通道对照，和不做中心化的特征对照。单独检验这一步与特征注入。

## 最终 2 km 输出

已在原有 [推理入口](src/module1/temporal_inference.py) 增加 `--experiment fire-2km`。默认原生，支持上轮冻结超分、任务微调 C13 与候选重排。每个原生格每次扫描最多一个告警。格内坐标不覆盖格心。已完成[批量产品与新一轮实测](results/module3/README.md)。独立推广验收另列，历史原生和超分锁保持不变。

## Module 3 任务微调与候选排序预案

原生、双三次、上轮冻结 EDSR 和 FHS 均保留。上轮 `e94bdcb` 结果已公开。此次仍按原 2024 年 4、7 月分区，每月前 3 个登记日训练，共 48 核心，第 4 日校准，共 16 核心，第 5 日开发，共 16 核心。仅训练日用于拟合神经网络和排序权重。三月 312 核心在方案和模型锁定后回放，作为同场回顾，不能独立验收。旧火点 FINAL 不读。

1. 从冻结 C13 EDSR seed17 出发，仅调输出卷积。先用同一输入合成 8→4 km 重建对照，再加训练窗 VIIRS 火点的相邻位置竞争损失，弱火加权。C13 推理只读粗辐射和有效掩膜，不输入标签、未来时次、FHS 位置或原生 2 km C07。细格辐射按 2×2 回投至原 4 km 父格，限制极端修正。比较投影前后、仅重建和任务微调。用合成重建误差及父格一致性检查是否损害辐射质量。2 km C13 没有直接真值。
2. 在冻结六路原生前 8K 并集上进行同额重排，分别比较原生投票、时空背景信号、弱火优先的同窗竞争学习以及加入不同 C13 信息。所有同对照的排序参数一致。必报固定强度消融和排序×任务超分的交互。用校准日检查背景负担，开发日选型时保留关闭开关的选择，不用三月挑模型。
3. 三月按原生 K 为主，另在共同域按官方 K，逐组复核原生、双三次、原冻结超分和 FHS。夜间主看 FRP<10 MW 同格命中、召回差、背景及新增和丢失，白天主看同一批参考格的地理距离、同格和一格内。跨核心一对一配对，按 UTC 日配对重采样，VIIRS 分星，高置信 MODIS 另计。回放结果无论正负均报告。原生默认入口不改变。

### 任务微调的第二轮检查

首轮 `7b49555` 已锁定。三月首轮的自由系数排序在原生 K 下出现背景告警增加、弱火减少。夜间六个名次特征中五个系数为负。第二轮保留原六路每路的正向贡献，学习非负的额外权重，分别检查邻域支持、历史信号、弱火权重、C13 及其交互。保留与原生完全相同的候选池。用原训练日拟合，校准及开发日都不允许增加目录背景告警和降低一格内命中，夜间还要求弱火不降；预设的固定消融与筛选结果并列报告。白天另在固定原生匹配上学习有界的格内坐标估计，始终保留原生网格和投影格心。两项都是看过首轮之后的探索，沿用旧数据，不能用作独立验证。

## Module 3 超分辨率接入与消融预案

本轮已按以下预案完成。见[正式研究报告与复现方法](results/module3/README.md)及[配对消融图](results/module3/ablation.png)。下文 Module 1 收尾时的超分计划与状态保留为历史记录。

以 `0c2f5ba` 的六路投票为原生对照。只用当前已公开回顾的 2024 年 3 月 312 核心、4 月和 7 月 80 核心。2026 年 3 月是旧超分权重来源，排除出本轮评价。旧火点 FINAL 保持封存。原生有效域按原检测器的 K 评价，官方共同域按 FHS 的 K 评价，两套计数分别复现。所有方法同一有效域、同一历史、相同名额，K=0 保留参考。FHS 只在共同域内作为对照，不参与特征和排序。

1. 先冻结模型、定标、分区及评价实现。C07 为同谱系 4 km 辐射到 2 km，C13 为在 8→4 km 训练的尺度迁移。对同一粗网格输入分别做双三次插值和冻结 EDSR seed17 推理。核查深度模型在现有标定域内的重建偏差，缺测不修改原生可评范围。现有原生 C07 观测留在检测路径中。
2. 比较同公式的原生、双三次及超分 C07 空间热峰证据。另在固定原生每路前 8K 名并集上，C07 残差和 C13 背景各设关、双三次、超分三态，交叉比较。按原生、只加一项、两项同时加入计算净变化与交互。固定分数后再允许新提名，量化新增入池、入选、命中和损失。历史特征只用已核验的过去时刻。复核不同种子及其他冻结架构的敏感性。
3. 主看原生名额下夜间 VIIRS 弱火同格与白天共同检出位置至 VIIRS 质心的中位、P90 距离。同步报告全体同格、一格内一对一、弱火、背景、配对样本量、同额 FHS 及高置信 MODIS。用相同的原生 2 km 网格按扫描合并，分别统计每组在不同日期的净增和损失。以原有逐日成对重采样区间作诊断。地理距离只在同一参考匹配集上比较，不能以少报难例换取更低误差。
4. 参数只在原开发窗口择定，任何已见数据上的结果只作回顾。全量回放前锁定主比较，保存失败分支和零变化。研究结果不改变默认检测器，独立推广验收另列。

### 第二轮空间约束

首轮在 `995d04e` 锁定权重和评分增益，在 `298f8bc` 回放。三月按原生名额，超分组合增加了白天一格内命中，两个共同样本集合的中位距离均变差。夜间扩池带来的池外入选为 7、11 个，同格命中均为零。第二轮因此只在每个 4 km 父格内重新选点，保持该父格原生告警数和原生候选池，得分与增益不变。比较双三次及超分的残差、背景和两项组合。此轮属于看过首轮后提出的探索，保留首轮主结果。

## 原生火点识别阶段汇报

**本轮计算已收尾。保留六路名次投票作为原生 2 km 研究基线，默认检测器不变。** 2024 年三月，在逐核心告警数相同的条件下，对照 S-NPP VIIRS，白天同格多命中 20 格次。对照 NOAA-20 VIIRS，白天少 4 格次，达到 FHS 命中数的 97.6%。夜间两组各少 2 格次，一格内一对一分别多 1 格次和持平。白天部分场景接近或超过了 FHS，夜间弱火仍有差距。先结束本轮优化，独立验证另列，未启动超分。

这份汇报将**可运行原生基线**、**与 FHS 的同额比较**、**此前已参与开发的场景回顾**分别呈现。下文所有检出数量的单位都是格次，即某一扫描中一个 2 km 原生格。同一场火可以产生多个格次。统计结果不能直接解释成独立火灾数、全盘业务精度或提前发现时间。

### 数据、空间尺度与时间尺度

| 数据或方法 | 空间尺度 | 时间尺度 | 本研究的用途 |
| --- | --- | --- | --- |
| FY-4B AGRI L1 | 文件中的 2 km C07、白天 C02/C03/C04/C06，4 km C07/C13 | 全圆盘标称 15 分钟，使用每一行的实际观测时间 | 提供当前热异常、背景、反射和历史变化，4 km 背景供同一父格的子格共享 |
| [官方 CLM](https://img.nsmc.org.cn/PORTAL/NSMC/DATASERVICE/OperatingGuide/FY4B/FY-4B_Product_Instruction_AGRI_CLM.pdf#page=4) | 星下点 4 km | 标称 15 分钟 | 质量可靠且晴空的掩膜复制到所属 2 km 子格，保留云边标记 |
| 本算法 | 原生 2 km 网格，逐格输出行列、经纬度、UTC 行时与分数 | 每个可用的 FY 扫描可计算一次，时间序列覆盖当前及向前一小时 | 用当前与已有历史排序。实际发报频率受影像缺档及处理耗时影响，本次未测全盘延迟 |
| [官方 FHS](https://img.nsmc.org.cn/PORTAL/NSMC/DATASERVICE/OperatingGuide/FY4B/%E9%A3%8E%E4%BA%91%E5%9B%9B%E5%8F%B7B%E6%98%9F%E4%BA%A7%E5%93%81%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E%E6%96%87%E6%A1%A3_%E7%81%AB%E7%82%B9%E7%83%AD%E7%82%B9%E6%A3%80%E6%B5%8B.pdf#page=4) | 星下点 2 km，同一 FY 网格 | 全圆盘标称 15 分钟 | 业务对照。只在回顾时提供共同有效范围和逐核心数量 |
| [VIIRS 活动火点](https://wiki.earthdata.nasa.gov/spaces/FIRMS/blog/2022/09/29/266967967/Characteristics%2Bof%2BVIIRS%2BMODIS%2Band%2BOLI%2BSensors%2Band%2BTheir%2BEffects%2Bon%2Bthe%2BSpatial%2BExtent%2Bof%2BDaily%2BActive%2BFire%2BData) | S-NPP、NOAA-20，标称 375 m | [每星通常每天约两次查看同一地点](https://wiki.earthdata.nasa.gov/spaces/FIRMS/blog/2024/09/20/391318378/How%2Bto%2Btrack%2Bdaily%2Bfire%2Bprogression%2Busing%2Bgeostationary%2Bactive%2Bfire%2Bdata)，过境时间随轨道和纬度变化 | 主要检验参考，分星昼夜统计。以同平台同分钟 FRP 小于 10 MW 为弱火 |
| [MODIS 活动火点](https://wiki.earthdata.nasa.gov/spaces/FIRMS/blog/2022/09/29/266967967/Characteristics%2Bof%2BVIIRS%2BMODIS%2Band%2BOLI%2BSensors%2Band%2BTheir%2BEffects%2Bon%2Bthe%2BSpatial%2BExtent%2Bof%2BDaily%2BActive%2BFire%2BData) | Terra、Aqua，标称 1 km | [各星按轨道过境](https://wiki.earthdata.nasa.gov/spaces/FIRMS/blog/2024/09/20/391318378/How%2Bto%2Btrack%2Bdaily%2Bfire%2Bprogression%2Busing%2Bgeostationary%2Bactive%2Bfire%2Bdata)，通常约昼夜各一次，局部有缺口与重叠 | 只对照高置信植被火，提供另一种空间尺度下的核查 |

以上空间尺度是标称值。高纬和大观测角的地面投影会扩大。极轨点转入 FY 2 km 格后比较，没有把 FY 结果当作 375 m 点位，也未用空间插值创造新观测。三月日期为 2024 年 3 月 19–28 日，S-NPP 与 NOAA-20 各有 80 个白天、76 个夜间计分核心，共 312 个，另两个 NOAA-20 夜间登记核心的原始通道同时为零，按原规则排除。4 月 26–30 日、7 月 5–9 日合计再核对 80 个已使用核心，只有 S-NPP 作为主参考。三月两颗星的窗口可能重复覆盖同一火场，避免跨组累加。

基础检测器沿用原来的 2026 年三月与 2024 年四、七月分区。白天为训练 39、校准 15、开发 20 窗，夜间为 45、17、18 窗。2026 年三月无配套 FHS，不纳入官方比较。原始 FY、FIRMS 点表和边界数据均留在原处，本机极轨目录仍按临时副本管理。未下载新数据，未核验节点上的长期档案。原始数据身份见[三月 FY 清单](results/module2/march_transfer_inventory.json)、[三月极轨点表](results/module2/firms_202403_targets.json)、[NOAA-20 登记](results/module2/firms_noaa20_2024.json)和[四、七月登记窗口](results/module1/local_evidence/windows.json)。

### 从卫星辐射到 K 个火点

![FY-4B 原生火点识别流程](results/module1/native/shortlist_flow.png)

**第一步，形成有效观测。** 配准同一扫描的两种 L1 分辨率、导航表与 CLM。保留质量有效、内陆、满足几何与热通道条件的格点，陆地边界内缩两格。太阳天顶角小于 90° 按白天处理，其余按夜间处理，卫星天顶角小于 80°。本实验严格采用 CLM=3 且 DQF=1。云边为不可靠或非晴空 4 km 格外扩一格覆盖的有效中心。完全遮云、缺档或整窗热通道同时为零时，不把无法评价的情形计作无火。

**第二步，分清当前异常与持续变化。** 每一块在 128×128 格核心周围各读 16 格，先在 160×160 窗中估计背景和打分，再限制到核心。用 2 km C07 亮温、4 km C07 与 C13 的背景关系、邻域对比和稳健离差描述热峰。沿用原入口最多向前 10 天的背景检索。短时序单独取前 60、45、30、15 分钟和当前残差，每一时次含有效标记。缺测用掩码标出，时间卷积不能看到未来影像。邻近扫描的时间戳也用于离线参考配准。

**第三步，计算六路分数。** 六路共享观测，不能视作六颗独立卫星。各路先在完整观测窗内计算，后续只在有效核心内比较名次。

| 评分 | 主要计算 | 解决的问题 |
| --- | --- | --- |
| ① 昼夜基础评分 | 白天按反射校正的梯度提升模型计算，夜间用梯度提升分数加局地标准化热异常 | 区分日照、地表热背景与局部热峰 |
| ② 位置树 | 输入多尺度热对比、2 km 子格与兄弟格反差、温差及时间变化。邻近的未标注位置低权重参与位置竞争 | 减少将告警放在热峰旁边的情况 |
| ③ 时序卷积 | 对每格的残差和有效标记做两层核宽 3 的一维卷积，融合当前像元和两层 3×3 空间卷积特征 | 使用持续、突增和邻域形态信息 |
| ④ 时空组合 | 白天合并热峰、温差、光学和时序分数的相对名次。夜间把完整时序网络与仅保留历史有效标记的网络之差限制在 ±2 后加入基础分数 | 夜间限制历史信息对当前观测的影响 |
| ⑤ 当前匹配滤波 | 在 3×3 格内提取 C07 超额与局地温差信号，按观测角分组学习方向滤波，截断响应后乘 0.5 加至热异常评分 | 定位有方向性的热斑 |
| ⑥ 时空匹配滤波 | 叠加历史热异常，最近到最远的权重为 1、0.65、0.4、0.25，按可用项归一化。时间支持不足时保留当前滤波响应 | 保留持续弱信号，并允许缺测回退 |

白天使用 C02、C03、C04、C06 反射率和植被指数，在 27×27 的局部窗口排除中心 3×3，至少 24 个清洁背景格才估计短波反射与 C07−C13 温差的关系。光学特征缺失或太阳过低时回退到热红外。基础模型以中心 60%、邻域最强证据 40% 融合，加入局地对照与有界排名补充，并保护强热峰。夜间基础模型取梯度提升树的决策分数，加上限制在 −4 至 25 的环窗标准化热异常。可查[白天模型](src/module1/daylight.py)、[夜间模型](src/module1/night_consensus.py)、[位置树](src/module1/fire_ranking.py)、[时序网络](src/module1/spatiotemporal.py)、[匹配滤波](src/module1/response_filter.py)和[六路入口](src/module1/consensus.py)。

**第四步，确定名额。** 原生推理用原检测器确定 K。白天使用 `optical_combined` 分数大于 1.090993 的位置。如果物理与光学候选重合至少 5 个且物理候选数不低于光学的 1.5 倍，取两者并集。夜间用低背景配置 `boosted_ring_z_1`，分数大于 3.172207。代码使用锁文件的完整精度。FHS 同额回放则在本算法与官方共同有效域中统计 K，官方 DQF=0、类别为 10 或 100，类别 10 为火点。传给重排器的是有效域和数量，官方火点坐标及极轨标签留在评价侧。

**第五步，从六路各前 8K 名中选 K 个。** K 表示每个核心的告警名额，8K 即其八倍。比如 K=3 时每路最多提名 24 格，合并同位置后最多 144 格，最终只保留 3 格。设 rⱼ(x) 为候选 x 在第 j 路完整有效核心中的名次，从 1 开始。得分为

$$
S(x)=\frac{1}{6}\sum_{j=1}^{6}\frac{K}{K+r_j(x)} .
$$

同格只入池一次，每一路都贡献自己的完整名次。对候选按分数从高到低选 K 个，并列按原生行列顺序决定。K=0 时输出空，参考分母不删。先选满各核心，再按用户矩形裁切。这个分数用于排序，未经火灾概率校准。见[选点实现](src/module1/shortlist.py)、[推理入口](src/module1/temporal_inference.py)和[锁定参数](results/module1/native/shortlist_lock.json)。

**为何采用名次投票。** 本轮另在原校准窗内学习同窗成对排序。只让已匹配正例与目录背景或相邻未标注位置竞争，邻近未标注位置权重 0.35，弱火加权方案把弱火权重提高到 3 倍。每个正例最多比较 16 个靠前竞争者。昼夜分别有 9,076、3,880 个位置对。开发窗用两档预定名额试算，白天为有效格数的 1,000 和 3,000 ppm，夜间为 100 和 500 ppm，非空窗口至少取一个。白天按同格数优先，夜间按同格数加弱火同格数优先，再比较同格和背景。两档累计结果如下，同一窗可重复计分。

| 校准或投票方法 | 白天同格 / 弱火，651 次告警 | 夜间同格 / 弱火，105 次告警 |
| --- | ---: | ---: |
| 六路名次投票 | **130 / 36** | **46 / 15** |
| 成对排序 | 17 / 13 | 32 / 10 |
| 弱火加权成对排序 | 14 / 11 | 31 / 12 |
| 弱火成对分数加三倍投票分数 | 16 / 13 | 35 / 11 |

因此昼夜都锁定投票。开发窗尤其是白天的表现说明这批竞争对学到的线性权重迁移较差。以上数字不能推断所有监督排序都无效。三月 2024 数据没有参与本轮拟合或开发选型，以往回顾已经使用过这些日期。

### 识别结果与比较口径

![本算法和 FHS 分别对照 VIIRS 和 MODIS](results/module1/native/shortlist_comparison.png)

**如何匹配。** 取 FIRMS 报告分钟的中点与 FY 实际扫描行中点做最近时间配对，最大偏差 ±450 秒。VIIRS 用标称或高置信的植被火，MODIS 用高置信植被火，分别在共同有效域内按扫描和原生格去重。同格召回率的分母是可评参考格次。另一项指标允许行、列各相差一格，合并同一扫描各核心后做最大一对一匹配。它表示火场附近的检出能力，包含斜向邻格，不能写成固定 2 km 半径。目录背景通过排除附近和相近时刻的已知火点得到，目录背景告警可含极轨漏标，不能直接当成真正误报。

下表除分母、名额与差值外均为**本算法 / FHS**。同格召回差为本算法减去 FHS，单位为百分点，括号为按 UTC 日期整日配对重采样 2,000 次的 95% 区间。每组只有 10 个日期，每个区间都包含零。不将该区间解释为等效性证明。

| 2024 年场景 | VIIRS 参考 | 各方告警 | 同格 | 召回率 | 召回差及区间 | 一格内 | 弱火同格 | 背景告警 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 月 S-NPP 白天 | 3,238 | 424 | **134 / 114** | 4.138% / 3.521% | +0.618 [0, 1.078] | 298 / 305 | 33 / 27 | 50 / 49 |
| 3 月 NOAA-20 白天 | 3,462 | 469 | 163 / 167 | 4.708% / 4.824% | −0.116 [−0.796, 0.345] | 290 / 308 | 26 / 28 | 64 / 67 |
| 3 月 S-NPP 夜间 | 2,120 | 17 | 9 / 11 | 0.425% / 0.519% | −0.094 [−0.323, 0] | 14 / 13 | 5 / 5 | 3 / 4 |
| 3 月 NOAA-20 夜间 | 1,954 | 28 | 10 / 12 | 0.512% / 0.614% | −0.102 [−0.298, 0] | 18 / 18 | 5 / 7 | 7 / 7 |
| 4、7 月 S-NPP 白天，已参与开发 | 751 | 52 | 28 / 25 | 3.728% / 3.329% | +0.399 [−0.283, 1.270] | 39 / 37 | 1 / 2 | 4 / 5 |
| 4、7 月 S-NPP 夜间，已参与开发 | 4,885 | 133 | 98 / 96 | 2.006% / 1.965% | +0.041 [−0.046, 0.123] | 127 / 126 | 15 / 15 | 3 / 4 |

三月 S-NPP 白天同格**相对增加 17.5%**，其来源为双方共有 88 个命中，本算法独有 46 个、FHS 独有 26 个。10 天里 4 天领先、5 天持平、1 天落后，净增的 20 格次中有 18 个来自 3 月 27–28 日。同格数量增加的同时一格内少 7 个，因此没有同时提高在火场附近找到火的能力。NOAA-20 白天相对少 2.4%。三月两个夜间组同格分别达到 FHS 的 81.8% 和 83.3%，没有达到前面用作描述的 95% 接近线。不能把各少 2 个写成百分比相近。

**MODIS 单列检查。** 3 月 S-NPP 白天共有 7 个 MODIS 参考，全部在零名额核心，两边同格及一格内均为 0。其余三月分组共同域内没有 MODIS 参考，检出率不可估。下表按有 MODIS 的时段列出，7 月数据来自已使用日期。

| MODIS 有效参考时间 | 高置信参考格次 | 同格，本算法 / FHS | 一格内，本算法 / FHS | 解读 |
| --- | ---: | ---: | ---: | --- |
| 3 月白天 | 7 | 0 / 0 | 0 / 0 | 强制同额时无法在这些核心告警 |
| 7 月 6 日白天 | 2 | 1 / 1 | 1 / 1 | 数量太少 |
| 7 月 8 日夜间 | 79 | **10 / 6** | **13 / 11** | 同格为 12.66% / 7.59%，仅一个 UTC 日期 |

### 夜间弱火为何难检出

1. **名额很少。** 三月 S-NPP 夜间只有 17 个名额对应 2,120 个参考，NOAA-20 有 28 个名额对应 1,954 个参考。即使每次告警对应一个参考，同格召回最多也只有 0.80% 与 1.43%。弱火参考为 2,065 和 1,902 个，其中 1,460 和 786 个落在 K=0 的核心，算法没有重新分配名额的权限。
2. **进入候选池的弱火少。** 六路各前 8K 名合并后，两组夜间分别为 260、411 格，覆盖弱火 52、48 个。即使事后知道参考位置，受每个核心的 K 限制，弱火同格上限分别为 14、19 个。实际各选中 5 个，说明排序仍有改善空间。上限借助标签计算，不能当作预测成绩。
3. **投票偏向多路靠前的点。** 本轮所有 FHS 同额组都没有选中六路名次全部在 K 之外的格点。8K 扩池提供了选择空间，这套规则没有把它转化成新的入选位置。下一阶段可固定候选范围与名额，检查新增空间信息是否能把弱火从较深名次提到前 K。
4. **不应把全部漏检归因于空间分辨率。** 同时存在极轨过境时间差、薄云或混合像元、质量筛选与配准误差。只凭这次对照无法量化各因素的因果贡献。完全遮云部分不属于上表的分母。

### 原生运行效果与适用场景

不提供 FHS 时，K 来自原检测器。以下用同一批三月窗、原生有效范围和逐核心原版名额，表中为**六路投票 / 原检测器**。这里的告警数量比 FHS 夜间名额多得多，不能用这张表宣称超过 FHS。

| 场景 | 各方告警 | 同格 | 一格内 | 弱火同格 | 背景告警 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S-NPP 白天 | 554 | 149 / 127 | 307 / 265 | 34 / 32 | 144 / 161 |
| NOAA-20 白天 | 624 | 198 / 163 | 329 / 275 | 37 / 27 | 149 / 191 |
| S-NPP 夜间 | 502 | 157 / 150 | 259 / 252 | 127 / 120 | 151 / 172 |
| NOAA-20 夜间 | 457 | 129 / 122 | 213 / 207 | 107 / 100 | 167 / 179 |

旧版名额下，两组夜间弱火各增 7 个，仍低于[先前弱火偏好试验](results/module1/native/alert_capacity.json)的 129、109 个。按 FHS 名额，六路投票与上一轮时空匹配滤波相比，三月 S-NPP 昼夜分别为 134 对 133、9 对 10，NOAA-20 昼夜分别为 163 对 167、10 对 10。适合把投票作为能复现的研究基线，同时保留现有默认版和先前强对照。

| 使用场景 | 当前证据与建议 |
| --- | --- |
| 东南亚白天 | 10°S–23.5°N、95°–130°E。三月 S-NPP 同格 123 对 99，NOAA-20 为 144 对 147。可用于持续监测、候选复核。若关注周边火场覆盖，两组一格内仍分别为 272 对 276、265 对 281。 |
| 夜间弱火与云边 | 三月夜间的共同域参考均在东南亚。云边同格分别为 1 对 3、2 对 3。夜间可跟踪热异常并保留证据供复核，不能据此保证弱火不漏。云边仅表示有效晴空中心靠近云或缺测，不能推断穿云检出。 |
| 高纬 | 北纬 50°及以上。三月白天同格 11 对 15、19 对 20。三月高纬夜间共同比较缺少有效参考和告警。四、七月已知窗中高纬夜间为 88 对 87。适宜作为特定季节的回顾，尚不支持高纬夜间跨季泛化。 |
| 高时间分辨率监测 | FY 可在两次极轨过境之间追踪变化。VIIRS 更适合核查小目标位置，MODIS 补充另一种观测尺度。当前配准评价只观察过境附近，未测发现提前量和过境间误报。 |

**下一步的公平比较。** 冻结现有原生评分、分块、日期、参考和告警预算。将来若接入超分，可先保持候选并集不变，只替换定位证据，再允许改变候选生成，区分重排收益与找回漏候选的收益。最终统一映射回原生 2 km，分别报告两套方法相对 VIIRS、MODIS 的同格、一格内、弱火与背景差异，单列缺测、云边和高纬。独立推广结论仍需没有参与过选型的日期。该设计未执行。

### 复核与复现

[完整结果](results/module1/native/shortlist.json)含各组日期、区域、分区、弱火、云边、背景、一格内和配对区间。[评价入口](src/module2/shortlist_evaluation.py)按原计分凭据、原始 FHS、已登记的影像缓存与冻结模型核查。三月两种名额下的对照计数、候选并集规模和逐核心同格上限均已复现。使用现有 FY Python 3.12.14 环境。实测 3 月 25 日 19:00 UTC 相邻核心各选 55、35 个，跨缝裁窗为 29 个，3 月 27 日 05:45 UTC 白天为 96 个。所有完整核心坐标及分数与离线回放逐项一致，跨缝子窗逐行一致。202 项测试、128 个子测试通过。校准阶段有求解器忽略输出选项的提示，测试有依赖弃用提示。

在本机采用 [README 环境变量](README.md)并将 `$r` 指向 `results/module1`，`$refs` 指向 `results/module2`。下列第一条命令可单独推理，输出目录需尚不存在。后四条说明从已有上游锁与本地派生数据重建的顺序，对应的结果已交付，程序会拒绝覆盖既有正式文件。

```powershell
& $py -B -m module1.temporal_inference --root $r --experiment shortlist --workload released --archive $archive --drop $drop --land-zip $land --countries $countries --region se_asia --detect 2024-03-25T19:00:00Z --window 1664 2304 128 256 --output "$r\native\data\shortlist_example"
& $py -B -m module1.shortlist --root $r --refs $refs --cloud-dir $cloud --land-zip $land
& $py -B -m module2.shortlist_evaluation --root $r --refs $refs --archive $archive --drop $drop --cloud-dir $cloud --land-zip $land
& $py -B -m module1.report_native $r --shortlist-flow
& $py -B -m module1.report_native $r --shortlist-comparison
```

下文保留各次试验的原始目的、选择规则与负结果。当前研究基线及尚未完成的独立验收以本节和[工作目标](#超分辨率前的长期目标和执行顺序)为准。

## 六路校准与夜间检出上限

**2024 年三月回顾中，弱火偏好方案按旧版名额在两组夜间各多命中 9 个弱火格次。换成 FHS 逐窗名额，两组仍落后。** 保留旧版默认检测器。两种名额与固定阈值三个试验使用各自的分母，不能相互替代。

### 评分与冻结

首轮复用六路原生评分，包括原光学或夜间热评分、位置树、时序卷积、上一轮时空组合、当前邻域和时空联合匹配滤波。各路并非独立观测。用校准背景把各路的中位数映射到 0、逐月最严阈值映射到 1。逐格去掉最高、最低两项后对另四项取平均，作为预定的主方案。另核查中位数与各路的固定阈值。见 `ce43e21` 冻结的[参数与逐月上限](results/module1/native/consensus_lock.json)。白天 1,000 ppm、夜间 300 ppm 是校准预算。

第二轮只用原校准窗的 VIIRS 正例与目录背景，三个校准月份各占相同总权重。每路分别对全部火点、弱火的同格经验频率做单调回归。主对照平均六路的全部火点频率。弱火偏好方案 `prefer_weak` 再将它与六路弱火频率等权平均。未把未知格当负例，未用 2024 年三月拟合。白天 15 窗有 909 个正例，其中弱火 605 个。夜间 17 窗有 1,869 个正例，其中弱火 1,272 个。在 `85838b1` 冻结[曲线](results/module1/native/reliability_lock.json)。它们只用于排序，不代表全域实际起火概率。推理名额由旧版根据当前 FY 观测生成，不读取极轨标签或 FHS。

### 旧版名额下的原生域

下表按“旧版 / 截尾平均 / 弱火偏好”排列。各方法保持每个核心的旧版告警数量。两组 VIIRS 过境分别计分。

| 组别 | 告警数 | 同格 | 一格内一对一 | 弱火同格 | 背景告警 |
|---|---:|---:|---:|---:|---:|
| S-NPP 夜 | 502 | 150 / 155 / 158 | 252 / 253 / 253 | 120 / 124 / 129 | 172 / 167 / 157 |
| NOAA-20 夜 | 457 | 122 / 126 / 132 | 207 / 211 / 212 | 100 / 103 / 109 | 179 / 172 / 168 |
| S-NPP 昼 | 554 | 127 / 148 / 145 | 265 / 310 / 304 | 32 / 35 / 32 | 161 / 142 / 147 |
| NOAA-20 昼 | 624 | 163 / 197 / 199 | 275 / 336 / 335 | 27 / 38 / 36 | 191 / 149 / 147 |

弱火偏好相对旧版的夜间弱火召回差为 +0.420、+0.461 个百分点。按 UTC 日期完整枚举的 95% 区间分别为 [+0.184, +0.876]、[0, +0.711]。S-NPP 有 5 天增加，NOAA-20 有 3 天增加且 25 日贡献了 7 格。高纬夜间弱火仅为 6 → 7、0 → 0，东南亚多云窗口为 7 → 8、4 → 4，密集窗口为 64 → 72、90 → 98。这些分层有交叉。

### 固定阈值与官方名额

截尾平均使用自身阈值时，白天同格为 88、106，低于同口径物理基线的 89、136，一格内为 188、191 对 219、233。夜间同格为 153、114 对 89、71，一格内为 255、192 对 153、124。四组目录背景告警率为 0.0251% 至 0.0468%。夜间达到物理基线的数值目标，白天未达到。NOAA-20 夜间固定档弱火只命中 93 个，低于旧版的 100 个。弱火偏好方案不使用该阈值。

共同域内按真实 FHS 逐核心告警数 K 计分时，下表按“FHS / 截尾平均 / 弱火偏好”排列。

| 组别 | 告警数 | 同格 | 一格内一对一 | 弱火同格 | 背景告警 |
|---|---:|---:|---:|---:|---:|
| S-NPP 夜 | 17 | 11 / 9 / 9 | 13 / 14 / 14 | 5 / 5 / 4 | 4 / 3 / 3 |
| NOAA-20 夜 | 28 | 12 / 9 / 9 | 18 / 18 / 17 | 7 / 4 / 4 | 7 / 7 / 8 |
| S-NPP 昼 | 424 | 114 / 130 / 135 | 305 / 297 / 295 | 27 / 34 / 31 | 49 / 50 / 52 |
| NOAA-20 昼 | 469 | 167 / 167 / 158 | 308 / 300 / 290 | 28 / 31 / 22 | 67 / 61 / 68 |

### 候选上限与日期不确定性

分数冻结后取每个核心中六路各自前 K、2K、4K、8K 名的并集。融合后从其他位置新选入的格次不计入候选池。理想同格数取池内参考数与 K 的较小值。邻格上限按同一扫描建立最大流，核心容量 K、各候选和参考限一次，允许跨核心边界匹配。最低背景、最高弱火、最高同格和最高邻格分别求解，不保证一套预测能同时达到。上限使用已知参考答案，不能当作实测收益。

| FHS 名额下的夜间组别 | FHS 实际 | 六路前 K | 前 2K | 前 4K | 前 8K | 任意共同格 |
|---|---:|---:|---:|---:|---:|---:|
| S-NPP 同格上限 | 11 | 12 | 14 | 14 | 14 | 17 |
| NOAA-20 同格上限 | 12 | 13 | 15 | 17 | 20 | 28 |

前 K 并集即使理想选点，每组也只有 1 个日期能比 FHS 多命中。放宽到全共同域，S-NPP 的最大增量分布在 20、23、26 日，其他 7 天最多打平，其中 2 天无共同参考。对 10 日经验分布有放回抽样，枚举 92,378 种日期次数组合，按各自的多项式系数加权并剔除零分母。完美排序的零增益概率为 (7¹⁰−2¹⁰)/(10¹⁰−2¹⁰)，约 2.825%。因此，即使 17 次告警全部命中，完整枚举分布的 2.5% 分位仍为零。

既有固定种子 2,000 次模拟只抽到 47 个零增益样本，理想排序的区间下界为 +0.025 个百分点。完整枚举为 [0, +0.982] 个百分点。NOAA-20 理想排序的完整枚举区间为 [+0.142, +2.379]。保留原模拟判据，另列枚举作为稳定性检查。不能凭模拟波动、理论上限或已见日期认定超过 FHS。高纬夜间仍无共同有效域。

[完整计数、日期区间与分区对照](results/module1/native/alert_capacity.json) · [夜间诊断图](results/module1/native/alert_capacity.png) · [复算说明](README.md#六路融合与候选上限复算)

分组指标中的同格、告警和背景计数可按不相交区域相加。一格内匹配须先拼接同一扫描，单独在有名额和零名额两类核心内配对会丢失跨界关联。3 月 19 日 18:30 UTC 的 S-NPP 例子中，按类别分别匹配为 19 和 9，拼接后是 29。完整样本的原版夜间邻格数采用 252，而非分组之和 251。

### 2026 年三月已发布窗口的跨年复核

**没有复现两组夜间弱火都增加的现象。** 在两轮参数锁定之后，按 `50764ba` 的登记重新评价 `26a18c3` 已公开计分的 31 个窗口。核对原日期、原矩形、相位、L1、CLM、极轨与陆地文件、原物理告警以及保存的正例和背景计数。使用原定 10 天历史背景和相邻扫描行时，不增加目标窗口。旧汇总只约束已保存的计数，不能据此声称旧掩膜每个像元都已经核对。

使用 2026 年原目录的三颗 VIIRS 参考和 MODIS 背景排除。没有同场 FHS。保持每个历史窗口的原版告警数，沿用原来 128、160 或 180 格窗口，不扩大到新的固定核心。下表同格与弱火均为“旧版 → 弱火偏好方案”。这些是同年 3 月的不同阶段和地域登记，不跨组、跨年合并。

| 日期与分组 | 时段 | 窗口 | 名额 | 参考 / 弱参考 | 同格命中 | 弱火同格 |
|---|---|---:|---:|---:|---:|---:|
| 26–27 日主组 | 昼 | 2 | 0 | 1 / 1 | 0 → 0 | 0 → 0 |
| 26–27 日主组 | 夜 | 1 | 1 | 2 / 2 | 0 → 0 | 0 → 0 |
| 26–27 日重复区域 | 昼 | 4 | 263 | 1,165 / 747 | 83 → 95 | 15 → 19 |
| 26–27 日重复区域 | 夜 | 4 | 48 | 295 / 285 | 29 → 28 | 24 → 24 |
| 28、30 日主组 | 昼 | 2 | 131 | 357 / 166 | 64 → 59 | 7 → 6 |
| 28、30 日主组 | 夜 | 2 | 28 | 154 / 138 | 11 → 9 | 6 → 6 |
| 28、30 日补充 | 夜 | 2 | 251 | 1,520 / 1,432 | 122 → 123 | 97 → 91 |
| 29、31 日区域主组 | 昼 | 4 | 13 | 58 / 47 | 3 → 3 | 1 → 1 |
| 29、31 日区域主组 | 夜 | 4 | 14 | 39 / 36 | 3 → 3 | 0 → 0 |
| 29、31 日区域补充 | 昼 | 3 | 27 | 9 / 7 | 0 → 0 | 0 → 0 |
| 29、31 日区域补充 | 夜 | 3 | 0 | 3 / 3 | 0 → 0 | 0 → 0 |

28、30 日夜间补充组，联合匹配滤波同名额命中 100 个弱火，旧版为 97 个，弱火偏好方案为 91 个。截尾平均按自身阈值在这组发出 259 次告警并命中 98 个弱火；在同日期白天主组只发出 59 次告警、命中 28 个同格参考，当前物理基线为 117 次告警、60 个命中。29、31 日白天区域补充组中，截尾平均有 26 次背景告警，比例为 0.172%。各组最多两天，不能用单个补充组表现代替完整验收。

[逐窗结果与原始校验](results/module1/native/transfer_202603.json)中 `original_physical` 是各历史实验的旧判据，`fixed.physical` 是现行统一物理基线。原测试日期已被上一阶段使用。该复核检验已冻结方案的跨期表现，不具备未见日期、未见事件的独立性。

## 格内配准与匹配滤波

**两个白天组的一格内定位在原版相同告警数下均有改善。夜间收益随过境组变化，严格 FHS 比较仍未通过。** 继续保留默认检测器。以下是同一批已发表过结果的三月窗口回顾，两个参考组分别计分。未平移影像、预测坐标或参考标签，未使用超分辨率。

### 热峰方向是否稳定

[配准核查](results/module1/native/registration.json)从已登记的 VIIRS 原表按 FY 实际扫描行中点重新配对。恢复每个格次中距行时最近的卫星和分钟，在该组内对重复经纬度保留最大有效正 FRP，再按 FRP 加权求连续格内质心。缺少正 FRP 时等权。质心任一轴距格心至少 0.35 格归为近边界。该质心描述目录检测位置，多点时可能相互抵消。过境时间差定义为 FY 行时减 VIIRS 分钟中点，保留原 450 秒上限。

逐格复核原生正例、弱火、300 秒以内参考，另验证冻结模型、共同域光学或夜间原评分、FHS 同格命中总数。方向诊断只选 5×5 内本组面板目录仅有一个参考格、3×3 都有效且有局地背景、C07 空间异常至少 2 K 且峰值唯一的样本。背景异常使用已有 ±96 K 截尾缓存。面板外点不计入隔离条件，因此不能解释为完全孤立的物理火场。

| 参考组 | 高纬样本数 | 高纬列偏移 | 东南亚样本数 | 东南亚列偏移 |
|---|---:|---:|---:|---:|
| S-NPP 昼 | 71 | +0.45 | 330 | −0.22 |
| NOAA-20 昼 | 58 | +0.39 | 350 | −0.27 |
| S-NPP 夜 | 3 | +0.08 | 78 | +0.07 |
| NOAA-20 夜 | 6 | +0.67 | 45 | +0.22 |

偏移为热峰列号减连续参考质心列号，正值向图像右侧，单位为原生格。只保留单个检测位置且行时差不超过 300 秒，白天高纬仅余 15、22 个样本，偏移变为 +0.03 和 +0.28 格。夜间高纬仅有 2、3 个出现合格峰值的日期。峰位区间仅重采样有合格峰值的日期。结果不足以确定统一定位偏差，不能按回顾结果硬移预测位置。

### 如何校正候选排序

在 `a3a0313` 登记试验，`61c3d55` 固定[匹配滤波模板](results/module1/native/response_lock.json)。只用原 45 个夜间及 39 个白天训练窗口。训练以 5×5 内的有效正例判断隔离，与上面使用面板目录的诊断条件有别。卫星天顶角以 45° 分档，对每档分别学习 3×3 的当前热异常、局地光谱温差和过去一小时的衰减加权异常。以全部正例和弱正例的均值各占一半，减去背景均值，通过正则化背景协方差降低背景波动的权重。模板是监督排序系数，无法解释为仪器的光学响应。

当前帧训练有 391 个夜间和 145 个白天孤立正例。加入历史后有 288 和 135 个，其中弱火 273 和 100 个。联合模板要求 3×3 的九格各有至少一档有效历史，九格的有效时刻可以不同。当前邻域完整而历史不足时使用当前模板，当前邻域也不完整时保持基础评分。白天基础为此前的光谱热峰，夜间为冻结热模型。`current` 只关掉本次滤波器的历史平面，基础评分和告警名额仍可能利用时序。评价前从完整观测窗生成分数，之后再取地理范围、核心区和对照共同域。

### 原生域，保持每核心旧版告警数

[逐组结果](results/module1/native/response.json)中的 `native` 使用旧版从 FY 观测产生的名额。表中三列计数依次为默认检测器、上轮时空卷积、本次预定联合模板。

| 组别 | 名额 | 同格命中 | 一格内一对一 | 弱火同格 | 背景告警 |
|---|---:|---:|---:|---:|---:|
| S-NPP 昼 | 554 | 127 / 146 / 146 | 265 / 294 / 314 | 32 / 33 / 36 | 161 / 142 / 150 |
| NOAA-20 昼 | 624 | 163 / 199 / 205 | 275 / 321 / 356 | 27 / 36 / 37 | 191 / 146 / 155 |
| S-NPP 夜 | 502 | 150 / 151 / 154 | 252 / 252 / 258 | 120 / 121 / 125 | 172 / 173 / 171 |
| NOAA-20 夜 | 457 | 122 / 126 / 123 | 207 / 207 / 202 | 100 / 104 / 101 | 179 / 178 / 183 |

相对时空卷积，白天一格内召回差的 UTC 日期配对 95% 区间分别为 +0.230 至 +0.890、+0.388 至 +1.812 个百分点。两个白天组竞争同一邻近参考而未匹配的告警从 65、88 降至 44、56，背景告警仍比时空卷积多 8 和 9 个。四组原生背景率 0.0481%–0.0603%，与同域物理基线相比，同格提升 50.7%–73.2%，一格内均增加。这是已知样本上的数值检查，不能据此晋级。

夜间弱火中低于 3 MW 的占约 78%。S-NPP 低于 3 MW 的默认命中为 62/1,669，联合模板为 69/1,669；3 至不足 10 MW 为 58/474 和 56/474。NOAA-20 对应为 46/1,520 和 48/1,520、54/431 和 53/431。仅用当前模板修正时，夜间弱火同格为 128、103，均高于联合模板的 125、101。高纬弱火在联合模板下仅命中 5/74 和 0/40。夜间弱火整体增益尚不稳定。

### 共同域，保持每核心官方 FHS 告警数

| 组别 | 每方告警 | 同格，新 / FHS | 一格内，新 / FHS | 弱火，新 / FHS | 背景，新 / FHS |
|---|---:|---:|---:|---:|---:|
| S-NPP 昼 | 424 | 133 / 114 | 301 / 305 | 33 / 27 | 51 / 49 |
| NOAA-20 昼 | 469 | 167 / 167 | 311 / 308 | 29 / 28 | 69 / 67 |
| S-NPP 夜 | 17 | 10 / 11 | 14 / 13 | 5 / 5 | 3 / 4 |
| NOAA-20 夜 | 28 | 10 / 12 | 18 / 18 | 5 / 7 | 7 / 7 |

夜间低于 3 MW 的同格命中为 2 对 2 和 2 对 6。两组高纬夜间无共同域。以上结果未同时满足同格增加、邻格不降和背景不增。原始 `direction` 对照中两个模板分别标准化，差值也包含尺度差异。另在 [common_scale](results/module1/native/registration.json) 中直接对相同系数做八种旋转与镜像的平均，保留原响应尺度。原生名额下，方向模板比同尺度对称模板白天多 13、11 个同格，夜间少 2、1 个。此消融用于解释模型，不据此选择新参数。

原始影像推理和缓存复算分别核对了 3 月 24 日 18:30 UTC 夜间当前模板、27 日 05:45 UTC 白天联合模板。128×128 窗口内为 32、96 个候选，位置及分数一致，64×64 子窗保留 7、25 个且字段逐项一致。见[推理和复算入口](README.md#复现时序弱火实验)。

## 弱火排名与短时双通道试验

**本轮没有更换默认检测器。** 使用已计分的 312 个核心，不扩样。原生域按原版逐核心发出的告警数重排，共同域按 FHS 逐核心的真实名额 K 比较，K 为零时保留分母。S-NPP 和 NOAA-20 两组从头到尾分开报告。下列结果都来自已知三月回顾窗口。

### 弱火在什么环节被遗漏

按每个核心内全部原生有效格的夜间冻结连续分数从高到低排序，并列按原生行列，名额向下取整。前几档是累计命中数。每个参考只贡献一次，不合并两次过境。[完整分区与排序统计](results/module1/native/spectral_change.json)中的 `ranks` 同时保留有无有效双通道历史的统计。

| 夜间组别 | 原生弱火 | 前 0.1% | 前 1% | 前 10% | 共同域弱火 | 其中 K=0 | FHS 实际名额 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S-NPP | 2,143 | 59 | 304 | 892 | 2,065 | 1,460 | 17 |
| NOAA-20 | 1,951 | 31 | 194 | 656 | 1,902 | 786 | 28 |

共同域的零名额核心有 18、19 个。另有 50、45 个核心没有共同有效格，其中包括所有已计分的高纬夜间核心。这两类窗口都不能在等量指标上贡献命中，但只有前一类计入共同域参考分母。原生高纬夜间 74、40 个弱火中有 16、3 个进入前 1%，不能据此判断高纬 FHS 优劣。

以原检测器严格局地背景下的 C07 温差达到 2 K 为诊断标记，对旧版实际漏掉的弱火逐格检查。这里检查同一格在当前和过去四个时刻的信号，区别于下面单时次的空间邻域诊断。

| 旧版夜间弱火漏检 | 同格当前达到 | 当前未达到或无背景，过去达到 | 五帧均可评且全低于 | 未见达到且序列不完整 |
|---|---:|---:|---:|---:|
| S-NPP，2,023 格 | 96 | 192 | 641 | 1,094 |
| NOAA-20，1,851 格 | 121 | 180 | 376 | 1,174 |

过去达到的两组中有 86、78 格曾至少两次达到 2 K。即使只接收重复信号，同样条件也覆盖 1,653、1,249 个目录背景格。不能直接把历史热峰作为当前火点。

### 双通道变化

在 `14175af` 登记试验并在 `4136644` 固定评分。仅使用因果且同昼夜相位的 15、30 分钟配对，计算 C07 变化减去对应原生父格的 C13 变化。主方案结合局地变化与重复热异常，白天进一步降低缺少独立证据的邻峰分数。比较仅用 C07、仅保留某一时次或连续支持。缺少配对时主方案不改变该格锚点分数。夜间锚点是原连续分数，白天使用此前探索的光谱热峰。未用 FHS 或参考火点构造预测量。后续复核补齐两端饱和检查，核对 1,831,559 个像元与滞后时次配对，额外饱和剔除为零，原评分和配对差异逐项复现。

| 共同域同告警数 | 真实 FHS 同格 | 双通道主方案同格 | 一格内，主方案 / FHS | 弱火，主方案 / FHS |
|---|---:|---:|---:|---:|
| S-NPP 夜 | 11 | 10 | 13 / 13 | 5 / 5 |
| NOAA-20 夜 | 12 | 9 | 18 / 18 | 4 / 7 |
| S-NPP 昼 | 114 | 108 | 291 / 305 | 32 / 27 |
| NOAA-20 昼 | 167 | 165 | 308 / 308 | 31 / 28 |

只使用 15 分钟双通道差分时，夜间两组弱火命中分别为 6 对 5、7 对 7，全部同格为 9 对 11、12 对 12。按旧版原生名额，弱火反而由 120、100 降至 116、89。`addb656` 进一步在前 1% 且前 15 分钟有有效配对的八邻接热斑内重新分配分数，夜间同格为 10、10，白天为 118、167。交换保持完整评分窗口内的分数集合，不保证裁切后每个热斑分到相同名额。两种比较都逐核心核对告警总量。仅在当前仍有正异常且过去多帧重复发热时加分，也没有持续获益。

### 一小时历史缺测与同父格对照

[历史核查记录](results/module1/native/lag_coverage.json)逐帧核对原件。下表的每列都是该档历史对全部原生夜间弱火的可用比例。同一火点格次有四次历史检查，不能把缺测次数当作独立火点数。

| 组别 | 前 15 分钟 | 前 30 分钟 | 前 45 分钟 | 前 60 分钟 |
|---|---:|---:|---:|---:|
| S-NPP | 90.8% | 86.5% | 73.9% | 48.5% |
| NOAA-20 | 86.6% | 66.3% | 53.0% | 42.0% |

按首个未通过条件归类，S-NPP 共缺 2,149 个历史格次，NOAA-20 缺 2,968 个。C07 无效分别占 1,415 和 1,628 个，云或无效 CLM 为 347 和 561 个，行时无效为 212 和 280 个，缺扫描为 14 和 352 个。余下为晴空背景不足。C07 无效项均落入非零、未匹配声明填充值、超出有效范围或定标表索引这一档，配套 4 km C07 和 C13 均有效且未饱和的组合为零。相关文件均有非零 `Sun Avoidance Flag`，同类标记下同时有大量可用的历史格次，不据此解释成因或整景删除。

在 `b9eabf3` 锁定同父格对照。仅对原背景不足、当前有效且历史同父格四个子格均可信的位置，用历史中心与其余三个原生子格的平均亮温差作补充。保留原值、补充掩码、补充真实测值三种输入。两组各有 110 个弱火参考额外获得历史值，其中原本完全没有历史的只有 15、5 个。相对原时空卷积，官方名额下两组命中均未改变。按原版原生名额，S-NPP 弱火维持 121，NOAA-20 从 104 降到 103。一格内由 252、207 变为 252、205。保持原模型，仅保留本轮诊断和方法对照。复算见 [README](README.md#复现时序弱火实验)。

## 夜间时序与白天定位实测

**目前保留旧版作为默认检测器。** 仅用已有资料进行三轮试验，优先研究夜间弱火。时空卷积在原生域按旧版名额重排后，两组夜间弱火各增加 1 和 4 格。按真实 FHS 名额，两组夜间同格仍少 2 格。白天同格有改善，一格内匹配仍有损失。各月角色和登记窗口均保持原样，没有独立验收结论。

### 输入与选型

- 原训练窗口为白天 39、夜间 45。夜间 2,383 个正例中有 1,829 个弱火，目录背景 441,525 格。每个时次仅取此前 15、30、45、60 分钟同相位、逐行时间在先且产品创建时刻不晚于目标的局地 C07 异常。未观测和值为零分别编码。离线产品的创建时刻无法证明实时到达延迟。
- 首轮用 [指数加权、累积和、变点、卡尔曼、提升树与 GRU](src/module1/temporal_detection.py)，另试白天逐个降低已选热峰附近候选的优先级。开发窗口夜间优先两档预算合计弱火同格命中，白天优先同格与一格内之和。首轮锁定夜间 GRU 增量融合、白天光学分支。第二轮用 [原生空间卷积与时间卷积](src/module1/spatiotemporal.py)。两层一维卷积按从旧到新的五个时次计算，空间分支仅看当前观测，3×3 位置损失允许多个真实正例分摊概率。未知格不作为二分类背景，但参与位置竞争。锁定夜间热值增量、白天联合排序。第三轮用 [三状态滤波](src/module1/fire_states.py)，从训练窗口估计背景、弱火和其他正例的热异常分布，主设置为 30 分钟记忆，另试 15 和 60 分钟。
- 每轮先保存参数再回放。见 [首轮锁](results/module1/native/temporal_lock.json)（`40bc614`）、[第二轮锁](results/module1/native/spatiotemporal_lock.json)（`6075eb3`）和[第三轮锁](results/module1/native/state_lock.json)（`3a12b81`）。2024 年三月未参与拟合、阈值校准或开发选型，但已知失误启发了后续方法设计。两档开发预算会重复覆盖同一火点。
- 从 314 个已登记核心恢复全部 312 个已计分核心的观测、掩膜与标签。两个联合零值核心仍跳过。用于 FHS 比较的 20 个有名额夜间核心中，S-NPP、NOAA-20 分别有 605、1,116 个弱火参考。原始滞后至少一档可用的有 594、1,093 格。首轮要求当前严格环形背景也可用，实际仅保留 542、1,014 格。第二轮保留缺测标记，并在当前观测合格时用局部对比补足当前残差。四档历史全部可用的弱火只有 93、349 格。

### 官方等告警量

每个核心在共同域采用实际 FHS 名额，零名额核心仍保留分母。下表列出开发或预先指定的方案。同格与一格内均为火点格次，后者按同扫描跨核心一对一匹配。斜线按 S-NPP、NOAA-20 排列。完整结果见 [首轮](results/module1/native/temporal_equal.json)、[时空卷积](results/module1/native/spatiotemporal_equal.json)、[状态滤波](results/module1/native/state_equal.json)。

| 时段与方法 | 同格 | 一格内 | 弱火同格 | 背景告警 |
|---|---:|---:|---:|---:|
| 夜间 FHS，名额 17 / 28 | 11 / 12 | 13 / 18 | 5 / 7 | 4 / 7 |
| 夜间 GRU 融合 | 8 / 8 | 14 / 18 | 4 / 6 | 3 / 7 |
| 夜间热值增量 | 9 / 10 | 14 / 19 | 5 / 5 | 3 / 7 |
| 夜间三状态先验 | 9 / 10 | 14 / 19 | 5 / 5 | 3 / 7 |
| 白天 FHS，名额 424 / 469 | 114 / 167 | 305 / 308 | 27 / 28 | 49 / 67 |
| 白天光学 | 128 / 153 | 281 / 273 | 36 / 25 | 53 / 69 |
| 白天时空联合 | 133 / 168 | 277 / 286 | 25 / 29 | 51 / 62 |
| 白天状态与竞争修正 | 125 / 161 | 303 / 306 | 33 / 29 | 54 / 61 |

夜间两组均只有 6 个 UTC 日期存在正名额，全部位于东南亚。时空增量相对 FHS 的同格召回差 95% 区间为 [−0.323, 0]、[−0.374, 0] 个百分点。白天时空联合的同格差区间为 [−0.389, +1.312]、[−0.722, +0.480] 个百分点。一格内差区间均低于零。逐扫描复核，白天时空联合有附近参考却因匹配竞争落空的告警为 55、68，FHS 为 28、41。白天允许主峰降权周边格后，这类竞争下降，但部分替代位置周围没有参考。例如 S-NPP 保护次峰的方案竞争数降到 11，附近无参考的告警增至 114。不能通过普遍压制相邻格解决定位问题。

### 原生域与旧检测器的公平比较

[首轮固定阈值](results/module1/native/temporal_fixed.json)和[第二轮固定阈值及旧版名额重排](results/module1/native/spatiotemporal_fixed.json)覆盖全部原生有效核心，包括 FHS 没有名额或没有判定的区域。下表按相同旧版名额排列，箭头从原默认检测器指向时空卷积重排。名额可直接由当次 FY 观测和旧版判据得到，推理无需业务产品。

| 组别 | 名额 | 同格 | 一格内 | 弱火同格 | 背景告警 |
|---|---:|---:|---:|---:|---:|
| S-NPP 夜 | 502 | 150 → 151 | 252 → 252 | 120 → 121 | 172 → 173 |
| NOAA-20 夜 | 457 | 122 → 126 | 207 → 207 | 100 → 104 | 179 → 178 |
| S-NPP 昼 | 554 | 127 → 146 | 265 → 294 | 32 → 33 | 161 → 142 |
| NOAA-20 昼 | 624 | 163 → 199 | 275 → 321 | 27 → 36 | 191 → 146 |

夜间弱火增益都来自东南亚，高纬没有提升。白天 S-NPP 增益很集中，去掉 3 月 27 日会从多命中 19 变为少命中 2。NOAA-20 白天逐一去掉日期后仍多 24–37 格。固定报告中的配对区间与数值门槛参照物理基线，不能直接解释为相对旧版的区间。

如果改用新模型自身的校准阈值，夜间热值增量两组发出 460、428 次告警，弱火命中 121、104，背景率为 0.0399%、0.0521%，一格内为 259、203。GRU 融合虽检出 145、121 个弱火，实际告警达到 715、748 次，NOAA-20 背景率 0.1328% 超过门槛。白天时空联合用新阈值只命中 94、97 格，一格内为 179、174，均未达到预定标准。调整阈值和改变排序的效果需要分开判断。

### 多长历史有效

[逐档消融](results/module1/native/night_lags.json)仅清零指定历史热值，保留掩码、当前影像、相同网络权重和名额。夜间增量为时间卷积得分减去同一网络只保留历史掩码时的得分，限幅后加到旧夜间评分。旧评分本身含时序，零分钟表示不加入这次额外的热值证据。

| 新分支可见的历史热值 | 无 | 15 分钟 | 30 分钟 | 45 分钟 | 60 分钟 |
|---|---:|---:|---:|---:|---:|
| S-NPP 原生旧版名额下的弱火命中 | 120 | 120 | 119 | 121 | 121 |
| NOAA-20 原生旧版名额下的弱火命中 | 100 | 102 | 102 | 104 | 104 |
| S-NPP 官方名额下的弱火命中 | 5 | 5 | 5 | 5 | 5 |
| NOAA-20 官方名额下的弱火命中 | 5 | 5 | 5 | 5 | 5 |

原生名额下，60 分钟相对零分钟的弱火召回差日期配对 95% 区间为 [−0.222, +0.432]、[0, +0.333] 个百分点。45 分钟后两组计数未再增加，尚无依据把 45 分钟当作最佳长度。

[试验推理入口](src/module1/temporal_inference.py)已用真实 FY 影像和官方 CLM 直接验证。3 月 24 日 18:30 UTC 夜间和 27 日 05:45 UTC 白天的两个 128×128 核心，新阈值分别报 33、17 格，旧版名额分别报 32、96 格。各方案与缓存复算的坐标和分数逐个一致。64×64 子窗分别保留 6、1 格和 6、22 格，所有候选字段与全窗裁切一致。详见[复现命令](README.md#复现时序弱火实验)。

## 原生召回损失与同告警数优化

本节记录上一阶段的候选排序试验。下文“收尾版”均指此前冻结的研究对照。该阶段仅改变候选排序，最新固定阈值和时序对照见上节。

### 多少参考格次能够被命中

2024 年 3 月 19–28 日的 S-NPP 和 NOAA-20 组使用不同过境时次，均已参与回顾，不合并。314 个登记核心中 312 个计分，NOAA-20 夜间高纬 2 个核心因原始热通道联合为零跳过。共同域要求原生可评且 FHS 质量可靠并给出火点或陆地判断。每个核心取 FHS 实际告警数 K，分数仅来自 FY 原生影像和冻结模型。先算完整窗口分数再限制共同域，逐核心排序取前 K 个，最后跨核心按扫描重做一格内一对一匹配。100 个 K 大于零的核心按原件恢复特征，逐个核对参考位置、旧排序和 FHS 决定。212 个 K 为零的核心保留全部分母，候选也必须为零。

| 组别 | 研究区目录格次 | 原生有效 | FHS 共同参考 | K 为零的参考 | 每方告警 | 同格理论上限 | 最高可能召回 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S-NPP 昼 | 7,717 | 3,267 | 3,238 | 196 | 424 | 419 | 12.94% |
| NOAA-20 昼 | 7,412 | 3,477 | 3,462 | 156 | 469 | 447 | 12.91% |
| S-NPP 夜 | 2,808 | 2,212 | 2,120 | 1,485 | 17 | 17 | 0.80% |
| NOAA-20 夜 | 2,840 | 2,017 | 1,954 | 801 | 28 | 28 | 1.43% |

同格上限等于各核心 min(K, 共同参考数) 之和。零名额参考已包含在预算损失内，不再重复相加。白天两组进入原生域前分别被云或可能云挡住 2,581 和 2,468 格，可能晴空另有 1,869 和 1,467 格。夜间共同域参考中约 97% 的 FRP 低于 10 MW。高纬夜间没有 FHS 共同域，夜间同告警评价只能说明东南亚。NOAA-20 白天高纬有背景的对照仅 1 日，低于预定的 2 日。

仅作敏感性检查时，用留存的夜间连续评分，将相同名额改在同一扫描、同一天或十天总量内分配。S-NPP 同格为 9、9、13，NOAA-20 为 8、8、8，FHS 为 11、12。整段统一排序需要访问未来时次，不能用来证明实时改进。

### 漏检处的原始 C07 信号

[单通道复核](results/module1/native/thermal_support.json)使用全部原生有效参考和默认检测器的实际漏检，包含零名额核心。以可靠晴空且通过行时和 C07 检查的像元为邻居，排除中心 3×3，用 11×11 环窗中位数，必要时扩大到 15×15，至少 16 个非饱和邻居。按 1、2、4、6 K 复算。以下为 2 K，邻格只描述热信号，不计入成功检出。

| 组别 | 默认同格漏检 | 同格达到 2 K | 仅邻格达到 | 9 格完整且都低于 | 邻格不全且未观察到 | 中心背景缺失 |
|---|---:|---:|---:|---:|---:|---:|
| S-NPP 昼 | 3,140 | 1,044 | 1,066 | 657 | 355 | 18 |
| NOAA-20 昼 | 3,314 | 1,135 | 1,079 | 768 | 325 | 7 |
| S-NPP 夜 | 2,062 | 138 | 325 | 1,221 | 376 | 2 |
| NOAA-20 夜 | 1,895 | 164 | 282 | 1,157 | 285 | 7 |

白天 FHS 命中而默认模型遗漏的 37、48 格中，37、47 格同格达到 4 K。说明优先检验热峰评分有直接依据。夜间的漏检中，周围与中心都未观测到 2 K 升温的比例为 77.4%、76.1%，其中包括部分邻格缺测。仅看 9 格完整且均低于 2 K 的严格子集，仍占 59.2%、61.1%。这类信号弱或观测不足的情况，不能仅据此归因于分辨率、配准误差或 VIIRS 漏标。

### 降低热异常门槛会增加多少告警

在 100 个 K 大于零的核心中，额外试验只按检测器的 C07 空间异常直接告警。单位为 K，只使用共同域，缺少有效背景时不报，不限制告警数。这项消融使用检测器的背景筛选，和上面的单通道诊断环窗不同。四档结果见 [thermal_thresholds](results/module1/native/spectral.json)。

| 组别 | 参考格次 | 2 K 命中 / 告警 | 2 K 背景告警率 | 4 K 命中 / 告警 | 4 K 背景告警率 |
|---|---:|---:|---:|---:|---:|
| S-NPP 昼 | 3,042 | 1,024 / 34,707 | 13.07% | 498 / 9,941 | 3.44% |
| NOAA-20 昼 | 3,306 | 1,165 / 32,025 | 13.10% | 557 / 9,350 | 3.57% |
| S-NPP 夜 | 635 | 84 / 1,314 | 1.39% | 21 / 90 | 0.070% |
| NOAA-20 夜 | 1,153 | 154 / 1,685 | 1.22% | 22 / 95 | 0.041% |

2 K 单项判据在四组均超过 0.1% 的背景目标。4 K 夜间两组虽能控制此项指标，实际告警数仍是 FHS 的 5.3、3.4 倍。因窗口按有无 FHS 名额筛选，这些数值不外推为全盘告警率。

### 新方法的实测

第一轮在 `1e538ef` 登记规则，使用 2026 年 3 月与 2024 年 4、7 月原训练日期，另拟合多尺度树模型和考虑相邻格次竞争的定位树。第二轮分别构造 5,301 个白天与 15,777 个夜间同窗位置对，拟合方向邻域排序，同时试验光谱热峰、短时升温与持续热异常。已匹配邻格不会作为负例，参与定位竞争的未知邻格也不会被计为已确认背景。各轮在原开发窗口按两档固定比例名额选型，先比较同格，再比较邻格和背景；同一开发窗口两次计分，不能当作独立样本。两轮参数分别固定在 [3b68973 的首轮记录](results/module1/native/ranking_lock.json)和 [8bd97b8 的第二轮记录](results/module1/native/localization_lock.json)。三月回顾窗口均未用于拟合。

[完整排序结果](results/module1/native/ranking.json)含首轮 8 个方案、第二轮 6 个方案及 14 个探索性对照。按 S-NPP、NOAA-20 的顺序，首轮开发选中的白天融合在三月同格为 129、149，夜间中心热峰为 10、10。第二轮开发选中的白天短时升温为 113、161，夜间持续热异常为 10、10。均未在两个过境组同时超过 FHS。

[第三轮光谱敏感性](results/module1/native/spectral.json)是在检查三月误差后进行的 50 组设置，含重复对照 `color_peak`。14 组白天同格数在两个参考组都高于 FHS，没有一组在两组白天都同时做到一格内不降、背景不增，夜间也没有一组同时提高两组同格数。保留探索性方案 `color_t0_s0`。它将冻结光学分支评分（夜间为冻结热评分）、局地光谱热峰和半权重的 C07−C13 温差相加，各项先在完整有效窗口转换为负对数上尾秩。夜间没有光学输入。分数不使用极轨标签、地理位置或 FHS。该权重在查看结果后选出，区间没有作多重比较校正。

| 组别 | 同格，新 / FHS | 一格内 | 背景告警 | 弱火 | 云边 | 同格召回差 95% 区间，百分点 |
|---|---:|---:|---:|---:|---:|---:|
| S-NPP 昼 | 123 / 114 | 295 / 305 | 53 / 49 | 34 / 27 | 74 / 61 | [−0.287, +0.815] |
| NOAA-20 昼 | 170 / 167 | 308 / 308 | 60 / 67 | 33 / 28 | 101 / 91 | [−0.141, +0.261] |
| S-NPP 夜 | 10 / 11 | 13 / 13 | 4 / 4 | 5 / 5 | 2 / 3 | [−0.161, 0] |
| NOAA-20 夜 | 10 / 12 | 18 / 18 | 7 / 7 | 5 / 7 | 3 / 3 | [−0.374, 0] |

白天同格相对 FHS 增加 7.89%、1.80%，召回差为 +0.278、+0.087 个百分点。分别去掉任意一个 UTC 日期后仍多 1–11、1–5 个，但同时去掉 27、28 日，S-NPP 反而少 3 个。S-NPP 白天一格内召回差区间为 [−0.487, −0.073] 个百分点。白天高纬仅为 12 对 15、20 对 20，收益主要来自东南亚。夜间差额集中在 S-NPP 19 日和 NOAA-20 27 日。28 日 S-NPP 有 816 个共同参考，却没有任何 FHS 名额。上述对照描述已知样本，不能给出独立优势结论。

再用实际行时分层，保持逐核心 K 和全部预测不变。时间差不超过 300 秒的夜间参考中，S-NPP 为 9 对 10（1,733 格），NOAA-20 为 7 对 9（972 格）。300 秒以上至 450 秒两组分别为 1 对 1、3 对 3。当前相对 FHS 的净差全部出现在更接近过境的观测中。仅保留较小时间差的参考也不能消除这个差距。

## 冻结的原生对照

以下记录此前称为“收尾版”的默认对照。后续使用已有配套数据继续优化，八、九月取数预案仍停用。原始档案及本机临时极轨表位置不变。

**采用原生遥感判据与机器学习结合的方案。** [运行入口](src/module1/__main__.py)按固定核心区计算，分别执行昼夜识别。光学分支结合热异常和反射通道，缺测时沿用热红外回退。白天在每个完整核心上计算物理候选集合 P 和光学候选集合 O。当两者至少有 5 个同格告警且物理候选数达到光学候选数的 1.5 倍时，保留两者并集。否则直接使用 O。这样只在两套方法对部分热斑达成一致、物理法又显示出明显更多热斑时补检。新增位置标记为 `dense_physical`，沿用其物理分数和原阈值。夜间用冻结的梯度提升树与热异常评分，阈值严格大于 3.1722073712488363。300 ppm 是校准时的预算，实际场景告警率可能更高。

**证据范围。** 这项触发条件是在查看三月失误后选出的。之前的 15 个白天校准窗口和 20 个开发窗口均未触发，未在这些窗口验证其增益。三月两组分别触发 5/80 和 8/80 个核心。按已保存的同口径告警位置重组，在触发窗口用已有极轨记录和行时复核弱火及背景，按扫描跨核心重新进行一对一匹配。夜间使用已核验的原分数阈值表。合计使用两个参考组各自的现有样本，未把两个参考组相加。详见[24 行回顾表](results/module1/native/review.csv)。本表的参考范围与原评测一致，仅覆盖十国静态研究范围。结果未用于独立晋级。

| 参考与时段 | 同格，基线 → 收尾版 | 相对提升 | 一格内，基线 → 收尾版 | 弱火同格 | 背景告警 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S-NPP 白天 | 89 → 127 | 42.7% | 219 → 265 | 32/2,131 | 161/290,805 |
| NOAA-20 白天 | 136 → 163 | 19.9% | 233 → 275 | 27/2,242 | 191/267,229 |
| S-NPP 夜间 | 89 → 150 | 68.5% | 153 → 252 | 120/2,143 | 172/355,598 |
| NOAA-20 夜间 | 71 → 122 | 71.8% | 124 → 207 | 100/1,951 | 179/303,506 |

相对原光学分支，白天两组分别多命中 24 和 57 个。东南亚白天收尾版同格命中 103/2,905 和 128/3,090，物理基线分别为 77 和 110。夜间低告警档减少了弱火命中，高纬夜间仅命中 10/88 和 1/54，均低于物理基线。原有 FHS 等告警对照只对应各自的冻结方法。没有把这次回顾中选择的组合标成已获独立验证或已胜过 FHS。具体调用见 [README](README.md)。

### 收尾组合的复核

在提交 `825a72a` 固定跨分支排序，再重放 13 个触发补检的白天核心。先在完整的研究区原生核心确认是否触发，用实测影像重新计算已有光学、物理两路的决定。核对同格位置、旧排序、FHS 和各分母后，才在 FHS 共同域限制告警数量。先取光学已报格，按光学分数从高到低排序。再取物理新增格，按物理分数从高到低排序。若仍有余量，按光学分数从其余格中补足。各层并列按原生行列顺序。其余白天核心与原光学分支顺序一致，夜间只变更阈值、未改变连续排序。各扫描先跨核心拼接，再做一格内一对一匹配。

| 参考与时段 | 有共同格的核心 / 有 FHS 告警的核心 | 每方告警 | 同格，本轮 / FHS | 一格内，本轮 / FHS | 弱火，本轮 / FHS | 背景，本轮 / FHS | 同格召回差 95% 区间，百分点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S-NPP 白天 | 65 / 41 | 424 | 121 / 114 | 281 / 305 | 34 / 27 | 59 / 49 | [−0.040, +0.604] |
| NOAA-20 白天 | 64 / 39 | 469 | 150 / 167 | 272 / 308 | 21 / 28 | 72 / 67 | [−1.144, +0.049] |
| S-NPP 夜间 | 26 / 8 | 17 | 9 / 11 | 14 / 13 | 5 / 5 | 3 / 4 | [−0.323, 0.000] |
| NOAA-20 夜间 | 31 / 12 | 28 | 10 / 12 | 19 / 18 | 5 / 7 | 7 / 7 | [−0.374, 0.000] |

按相同告警数直接比较时，白天光学单支同格为 128、153，均高于补检后的 121、150。补检提高了固定阈值下的命中数，不能据此推断相同复核名额下的排序能力也提高。两组夜间的 FHS 对照完全来自东南亚。高纬夜间的共同分母为零，不能把表中的零计数解释为零召回。[同口径对照表](results/module1/native/paired.csv)及[窗口绑定与区间](results/module1/native/paired.json)。

使用[日期稳定性记录](results/module1/native/stability.json)分别复算固定阈值结果。每次删除一个完整 UTC 日期，沿用原预测及规则。在四组各 10 次复算中，同格相对增幅最小为 15.2%，一格内命中均不低于物理基线。去掉 3 月 27 日后，两组白天同格仍为 88 对 54 和 97 对 71。另以 UTC 日期为单位做 2,000 次配对自助重采样，固定种子 0。NOAA-20 夜间一格内召回差的 95% 区间为 −0.107 至 +5.927 个百分点，不能排除无增益。以上都使用已经查看过的日期，且没有按折重新训练，属于敏感性分析。

旧图像模型的完整连续分数没有全部保留。[二值告警对照](results/module1/native/decision_counts.csv)逐核心取双方已报告警数的较小值 K，均匀无放回保留 K 个时，期望同格命中数为原命中数乘以 K 再除以原告警数。单边或双边无告警时双方贡献均为零，单边窗口数另列。相同窗口和共同域下，S-NPP 白天与图像 U-Net 对齐 191 个告警，期望同格 34.12 对 19.40，NOAA-20 白天对齐 227 个，期望 48.66 对 26.44。NOAA-20 夜间与物理基线对齐 235 个告警时为 62.01 对 64.00。各方法对的 K 不同，这些期望值只衡量二值决定的选点效果，不能替代连续分数的前 K 位表现。

[本机可用性清单](results/module2/native_coverage.json)共核实 504 组配套时次，均有 FHS、CLM 和同版本 2 km、4 km L1。按 UTC 日期依次排除拟合日期的 165 组、两组三月回顾日期的 175 组，再排除过去 10 天内同名义时刻历史不足 3 天的 156 组。余下 8 组集中在 2024 年 3 月 18 日 17:00 至 19:00 UTC，均为夜间，部分窗口已在前期筛查。即使全部可用，仍只有 1 个夜间日期，白天为 0，达不到昼夜各区域至少 4 个参考日期的要求。遵照当前资料范围，不扩样，也不降低独立验收标准。

## 超分辨率前的长期目标和执行顺序

**目标一 · 原生优化阶段已收尾。** 只用已有 FY-4B AGRI 原生 2 km 数据。每个核心的六路冻结评分各取前 8K 名，去重后从中选出恰好 K 个告警，优先提高夜间弱火检出，同时改善白天定位。K 为本核心的名额，K 为零时保留参考分母。模块 1 仅用当前与历史观测排序，模块 2 在共同域提供官方告警数量并分别对照两套告警和 MODIS、VIIRS。日常推理名额仍从原检测器计算。不下单、不新增数据、不启动超分辨率。

用户将本轮范围调整为取得可比较的原生基线并尽快汇报。按原有 S-NPP、NOAA-20 昼夜四组报告。允许部分场景接近 FHS，同时至少一组同格超过。“接近”按本轮分析约定描述为同域同额同格命中达到 FHS 的 95% 且不超过它，另报原始差值、弱火、一格内一对一、背景和分日表现。FHS 零命中时只报差值，参考分母为零时不评价。MODIS 单列，不能把不同过境组的参考相加。用过的场景仅作回顾。三月白天一组超过、一组接近，夜间一格内持平或略高，同格仍落后。详见[阶段汇报](#原生火点识别阶段汇报)。

**目标二 · 独立验收另行开展。** 以下为将来独立验证和替换默认版的严格条件，当前算法试验不依赖新的日期。

主比较按每个核心的真实 FHS 告警数取相同数量，K 为零的核心保留分母。S-NPP 和 NOAA-20 分开评价。每组要求同格增加、一格内一对一命中不降、背景告警不增，日期配对区间下界大于零，且两区样本覆盖达标。另用固定阈值检查原生背景告警率不超过 0.1%、同格相对同口径物理基线提高至少 10%、一格内不降。原生域、共同域和不同名额不可混用。只用原训练、校准和开发日期拟合并选型，先锁定再回放，已见日期仅供诊断。未达到标准时保留已冻结基线，不将回顾结论视作独立验收。

| 工作 | 主要实现 | 完成证据 |
| --- | --- | --- |
| 输入与档案 | [同场索引](src/module2/fhs_replay.py)、[分季核验](src/module2/seasonal_benchmark.py) | 原件保留原处，登记日期、星下点、两档 L1 版本、完整扫描起止、CLM 和 FHS 身份、异常与实际历史。点表先核对 20 份文件的来源、字节数和哈希。节点归档未验证时保留临时副本。 |
| 开发和锁定 | [局地热异常](src/module1/local_evidence.py)、[校准程序](src/module1/local_calibration.py) | 日期、样本和代理事件跨组检查，固定昼夜参数、依赖和验收条件，选型时不读取外部检验得分。 |
| 识别和分块 | [固定核心区推理](src/module1/core_inference.py) | 不传火点目录和 FHS，只用原生通道、定位、官方云掩膜和陆地包。核对空窗、缺档、双通道整窗零值、裁窗、重叠边缘和实测候选一致性。 |
| 独立验证 | [预选窗口](src/module2/independent_windows.py)、[配对评价](src/module2/paired_metrics.py) | 昼夜分别在独立日期的原生域计分，并在共同域与 FHS 比较。报告相同总告警量下的命中、分组样本数、漏检和配对差异的不确定性。 |
| 后续决策 | 本节、[进度](progress.md)及 [README](README.md) | 复核是否达到晋级标准。低于门槛时保留对照，查明原因并在另外的未用日期再验证。新检验结果一旦用于诊断或改进，不能重复作为独立验收。 |

### 三月跨月份复核与错时过境检验

**两组回放都暴露了白天漏检。夜间检出增加，但背景告警在东南亚偏高。** 2024 年 3 月是前期已看过的月份，没有用于这两个模型的训练或校准。本次只检验冻结模型在另一个月份的适用范围，不能替代八、九月正式验收。[复现步骤](README.md#三月回顾检验复算)和[昼夜对照图](results/module1/march_transfer.png)。

- [S-NPP 登记](results/module2/march_transfer_windows.json)先在 `b9757b9` 提交，随后计分。核对 240 组、960 个 FY 文件。3 月 19–28 日按每区、每日、每个昼夜时段选一个扫描，要求至少三个同名义时段历史日，按最多三个参考富集核心的 S-NPP 去重格次总和择优，并列取较早时次。尽量附加一个邻近空目录对照。只看卫星几何、实际行时和点表。白天 80 个、夜间 76 个核心，东南亚 3 月 22 日夜间无匹配窗口。
- 在 S-NPP 核心中，按相同行时和位置没有配对的常规或高置信度 NOAA-20 植被火点。由 [NASA FIRMS 分国年度目录](https://firms.modaps.eosdis.nasa.gov/country/)取得另外 10 份 [NOAA-20 表](results/module2/firms_noaa20_2024.json)，核对大小、哈希、卫星编号、版本、时刻、坐标和质量字段。在 `e5ba888` 提交[第二组登记](results/module2/noaa20_march_windows.json)，排除前组全部目标扫描，另选 35 个扫描，白天 80 个、夜间 78 个核心。夜间 2 个高纬核心因 C07 和 C13 均为零被排除，没有换窗。
- 第一组只用 S-NPP 正例，第二组只用 NOAA-20 正例。MODIS 始终单列。第二组在原有背景排除中加入 NOAA-20 的所有类型和置信度。背景按行时前后 450 秒及周围一格的目录记录排除。两组的覆盖范围、时刻和背景定义存在差异，不能把结果相减归因于卫星型号。两组可以覆盖同一持续火场。

#### 固定阈值下的原生可评域

每个格次是一次扫描内一个合格的 2 km 格。下表各单元格按“主候选 / 物理基线”排列。一格内命中按同一扫描跨核心拼接后，做切比雪夫距离不超过一格的一对一最大匹配。

| 参考与时段 | 参考格次 | 同格 | 一格内 | 弱火同格 | 背景告警 | 背景格次 | 主候选背景率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [S-NPP 白天](results/module1/daylight/march/pooled.csv) | 3,267 | 85 / 89 | 180 / 219 | 30 / 22 | 195 / 321 | 290,805 | 0.0671% |
| [NOAA-20 白天](results/module1/daylight/noaa20/pooled.csv) | 3,477 | 100 / 136 | 158 / 233 | 18 / 23 | 171 / 411 | 267,229 | 0.0640% |
| [S-NPP 夜间](results/module1/night_consensus/march/pooled.csv) | 2,212 | 192 / 89 | 315 / 153 | 160 / 66 | 330 / 2,181 | 355,598 | 0.0928% |
| [NOAA-20 夜间](results/module1/night_consensus/noaa20/pooled.csv) | 2,017 | 161 / 71 | 273 / 124 | 136 / 53 | 404 / 2,561 | 303,506 | 0.1331% |

白天 S-NPP 高纬主候选命中 28/362，基线 12/362。东南亚主候选 57/2,905，基线 77/2,905。NOAA-20 东南亚主候选 73/3,090，基线 110/3,090。密集组中两组主候选分别命中 55 和 83，低于基线的 74 和 120。光学对照在两组白天同格分别为 103 和 106，一格内为 200 和 185，仍低于对应物理基线的一格内计数。按每个核心匹配物理基线实际告警数后，白天两组主候选同格变为 116 对 89、156 对 136。固定阈值的输出数量与候选排序需要分别评价。

夜间 S-NPP 高纬主候选命中 11/88，基线 12/88。NOAA-20 高纬为 2/54 对 5/54。两组高纬参考均少于 100 个，夜间整体提升集中在东南亚。东南亚多云组的 S-NPP 同格为 16/332 对 10/332，NOAA-20 为 9/206 对 3/206。两组多云区域主候选的背景告警率均超过 0.13%。不能把夜间整体改善外推到全部高纬与云区。

#### 真实 FHS 的等告警比较

FHS 共同域限定为 DQF=0 且有火点或陆地判断的格次。每个核心单独对齐到 FHS 实际告警数，以冻结的连续分数排序。表内命中按“本轮方法 / FHS”排列。差值单位为百分点，区间按整 UTC 日期配对重采样 2,000 次，固定种子 0，只用于描述。本表未作多重比较校正。弱火按同一卫星同一分钟同格内去重聚合的 FRP 小于 10 MW 识别。

| 参考与方法 | 共同参考格次 | 每方告警 | 同格 | 一格内 | 弱火 | 背景告警 | 同格召回差的 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [S-NPP 白天主候选](results/module1/daylight/march/equal_alerts.csv) | 3,238 | 424 | 101 / 114 | 233 / 305 | 32 / 27 | 77 / 49 | [−1.001, +0.255] |
| [S-NPP 白天光学](results/module1/daylight/march/audit.json) | 3,238 | 424 | 128 / 114 | 281 / 305 | 36 / 27 | 53 / 49 | [0.000, +0.734] |
| [NOAA-20 白天主候选](results/module1/daylight/noaa20/equal_alerts.csv) | 3,462 | 469 | 130 / 167 | 230 / 308 | 31 / 28 | 88 / 67 | [−2.377, −0.369] |
| [NOAA-20 白天光学](results/module1/daylight/noaa20/audit.json) | 3,462 | 469 | 153 / 167 | 273 / 308 | 25 / 28 | 69 / 67 | [−0.968, 0.000] |
| [S-NPP 夜间主候选](results/module1/night_consensus/march/equal_alerts.csv) | 2,120 | 17 | 9 / 11 | 14 / 13 | 5 / 5 | 3 / 4 | [−0.323, 0.000] |
| [NOAA-20 夜间主候选](results/module1/night_consensus/noaa20/equal_alerts.csv) | 1,954 | 28 | 10 / 12 | 19 / 18 | 5 / 7 | 7 / 7 | [−0.374, 0.000] |

**夜间的 FHS 对照仅来自东南亚。** S-NPP 高纬 40 个已评分核心、NOAA-20 高纬 36 个已评分核心均无共同有效格。核对 [S-NPP 88 个参考格](results/module1/night_consensus/march/fhs_temperature.json)及 [NOAA-20 54 个参考格](results/module1/night_consensus/noaa20/fhs_temperature.json)，两档 L1 与 FHS 的起止时间一致。代码 126 和 127 在两组分别出现 54、34 次和 52、2 次，均为 DQF=0。按照[国家卫星气象中心 FHS 产品说明](https://img.nsmc.org.cn/PORTAL/NSMC/DATASERVICE/OperatingGuide/FY4B/风云四号B星产品使用说明文档_火点热点检测.pdf#page=4)，这两码对应中波和长波的 200 K 以下筛查。配对 L1 的 C07、4 km C08 和 C13 实测均未低于 200 K。原 2 km C08 标注范围与查找表不一致，未拿它作物理证据。现有资料不能解释产品内部输入、预处理或版本差异，不将这些编码记为无火或 FHS 漏检。

#### 位置与工作点敏感性

去除与同扫描旧扩窗有交集的核心后，[S-NPP 白天](results/module1/daylight/march/sensitivity.csv)主候选同格 48/1,316，基线 34/1,316，[夜间](results/module1/night_consensus/march/sensitivity.csv)主候选 128/1,306，基线 58/1,306。若再不分时刻地排除所有旧区域，两个时段都不剩可评正例。排除拟合位置和周围一格后，两组白天主候选为 76/2,956 和 87/3,077，基线分别为 79 和 115。另把 30 小时内相距至多一格的参考位置连成代理事件，S-NPP 白天 2,141 个事件中 125 个跨日期，夜间 1,310 个中 91 个跨日期。代理事件及按日区间都不能当作独立真实火场的统计推断。

[夜间阈值对照](results/module1/night_consensus/transfer_thresholds.csv)直接复用原有四档校准阈值。下表只看固定候选集内更严格的筛选。每项按“S-NPP / NOAA-20”排列。

| 校准预算，每百万背景格次 | 同格命中 | 一格内命中 | 弱火命中 | 背景告警率 |
| ---: | ---: | ---: | ---: | ---: |
| 700，原主方案 | 192 / 161 | 315 / 273 | 160 / 136 | 0.0928% / 0.1331% |
| 500 | 175 / 146 | 295 / 246 | 145 / 122 | 0.0737% / 0.0992% |
| 300，可选低告警 | 150 / 122 | 252 / 207 | 120 / 100 | 0.0484% / 0.0590% |
| 150 | 114 / 91 | 198 / 148 | 87 / 71 | 0.0256% / 0.0353% |

500 档在两组东南亚仍略高于 0.1%。300 档在两组高纬、东南亚以及多云东南亚都低于 0.1%，代价是损失 40 和 36 个弱火命中。原主方案的 330 和 404 个背景告警中，分别有 59 和 5 个在前后一小时、一格邻域内出现另一颗 VIIRS 的常规或高置信植被火。这个时间范围只用于排查潜在漏标，不从原告警数扣除。300 档是看过回顾结果后的可选设置，不替代已经冻结的独立检验主方案。

#### 高纬夜间增加中波红外通道是否有帮助

[国家卫星气象中心 AGRI 参数](https://sac347.nsmc.org.cn/nsmc/en/theme/FY4B_instrument.html)给出的 C07 和 C08 都位于 3.75 μm，量程及原生网格不同。按 `5b6f9bf` 固定的设计，先用相同时次的原生观测复现全部夜间告警。再比较原评分、增加 4 km C07−C13 异常、增加 4 km C08−C13 异常或增加两者较小值。只用两个通道都有效、未饱和且有共同晴空背景的父格。控制不足时保留原分数。原告警数为零的窗口在第一种比较中不能新增告警，故另设每个核心取有效格数的千分之一并向下取整的第二种口径。

| 参考 | 有共同辅助证据的参考格 | 原告警量 | 原模型 / 加 C07 / 加 C08 同格 | 统一名额数 | 原模型 / 加 C07 / 加 C08 同格 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [S-NPP](results/module1/night_consensus/march/cold_signal.json) | 62/88 | 89 | 11 / 11 / 11 | 139 | 9 / 9 / 10 |
| [NOAA-20](results/module1/night_consensus/noaa20/cold_signal.json) | 30/54 | 140 | 2 / 2 / 2 | 88 | 1 / 2 / 2 |

原名额下，S-NPP 有 20 个参考格、NOAA-20 有 2 个参考格所在核心无告警。统一名额下，C08 相对 C07 的同格召回差在 S-NPP 为 +1.14 个百分点，按日期重采样的 95% 区间为 0 至 +3.92 个百分点，NOAA-20 差值为零。没有证据把 4 km C08 设为必需输入，也不能根据这项小样本试验断言传感器分辨率是漏检的唯一原因。

#### 白天补检为什么暂不采用

三月 S-NPP 回放中，3 月 27 日东南亚 06:45 UTC 单场主候选命中 14/893，物理基线 35/893。另一个时次 NOAA-20 的 05:45 UTC 扫描，主候选命中 20/357，物理基线 65/357。两次观测的火点分母不同。这些结果提示强热斑密集时，按局地相对排序补检仍可能漏掉有效的物理候选。

[两分支补检](src/module1/adjacent_support.py)在读取 NOAA-20 白天得分前于 `8abe8a9` 单独锁定。原有两套模型的回放当时已经启动，补检假设受 S-NPP 回顾启发，只作补充诊断。设 A 和 O 分别为热红外主候选和光学分支相对原阈值的分差。补检分数取 O 与 `min(A, 邻域内最高 O)` 的较大者。选定半径两格，联合阈值 0.0457853428138858。光学分支在缺测时可回退到热红外。不能仅凭分支名认定有有效反射观测。

| 数据与方法 | 同格命中 | 一格内 | 弱火命中 | 目录背景告警 |
| --- | ---: | ---: | ---: | ---: |
| 开发集主候选 | 49 | 78 | 13 | 123 |
| 开发集光学分支 | 53 | 87 | 11 | 99 |
| 开发集补检 | 54 | 86 | 13 | 96 |
| NOAA-20 主候选 | 100 | 158 | 18 | 171 |
| NOAA-20 光学分支 | 106 | 185 | 14 | 119 |
| [NOAA-20 补检](results/module1/daylight/noaa20/adjacent_support.json) | 101 | 167 | 12 | 138 |

在 [80 个 NOAA-20 核心复算](src/module2/adjacent_check.py)中，逐格核实主候选、光学分支、物理基线和 FHS 的位置与计数。相对原光学分支，保留 342 个告警，新增 77 个，筛掉 58 个。新增的 10 个同格命中不足以补回被筛掉的 15 个。对全部 32 个出现新增告警的窗口再做无标签回放，77 个新增告警都能在邻域内找到高于补检阈值且具有真实光学观测的支持格。开发期相对原光学分支新增 26 个告警，其中 25 个有真实光学支持。详见[逐阶段归因表](results/module1/daylight/adjacent_evidence.csv)。

另做[密集热区诊断](results/module1/daylight/model/dense_screen.csv)。当物理基线与光学分支的共同告警数分别达到 3、5、7、10 个时，试验保留物理分支。先保留其他窗口的原光学告警，再用每月剩余预算校准触发窗口的分数。物理分数使用 `arctan((物理评分 − 原阈值)/3)`，与光学分差取最大值。直接合并时三月校准背景告警为 122 个，超过允许的 90 个。重新校准后，前三种触发条件在开发集分别命中 40、47、47 个，弱火命中 8、9、9 个，均少于原光学分支。10 个共同告警的条件在开发集从未触发。后续需要补充跨日密集火场和匹配背景，当前不部署该规则。

<a id="独立检验的陆域对照检查"></a>

### 原独立检验的陆域对照检查（历史预案）

在 8 月和 9 月目标影像到件之前，使用已登记的 S-NPP 点表和标称行时检查空对照。这里的“空”只表示整个 160×160 扩窗内没有按行时分配给该扫描的 S-NPP 常规或高置信植被火点。其他传感器、其他火源类别和真实无火状态仍需另外判断。原选择只检查中心点的区域与观测角，可能选到整块海面。

[对照登记程序](src/module2/control_support.py)保持所有原定时次、参考富集核心和每组至多一个对照。用静态定位表、太阳和卫星角度、区域、向内收缩两格的陆域以及向内收缩一格的十国目录范围取交集。原对照有至少 4,096 个这样的核心格就保留。若不足，按距任一富集核心的曼哈顿距离从近到远查找空对照，行列方向分别最多偏移两块，并列按行、列排序。4,096 是本次预先选择的四分之一核心面积，旨在减少海面和狭窄岸线对照。找不到合格对照时在草案和登记记录中保留坐标，标为 `no_qualifying_control`，不计入正式对照。不得在看到实际云、热异常、FHS 或模型得分后再选一次。

| [标称行时预估](results/module2/control_support.csv) | 原有充足内陆面积的日期 | 调整后日期 | 原静态格次 | 调整后静态格次 |
| --- | ---: | ---: | ---: | ---: |
| 8 月夜间高纬 | 6/6 | 6/6 | 75,051 | 75,051 |
| 8 月夜间东南亚 | 5/6 | 6/6 | 67,828 | 75,549 |
| 9 月白天高纬 | 6/6 | 6/6 | 97,650 | 97,650 |
| 9 月白天东南亚 | 2/6 | 4/6 | 26,519 | 48,598 |

预估使用扫描开始加 900 秒乘以行中心在全盘中的比例。表内静态格次尚未扣除云、辐射质量和其他条件。9 月 20 日和 24 日的东南亚预估对照不足。正式登记必须从实际时钟复核原选窗，保存原始草案、控制规则和调整记录。随后只用正式登记表及其本地提交计分，最低覆盖要求不变。已有的四月、七月检验不重选对照。

### 白天弱火与光学对照

**正式白天候选优先改善弱火。** 以原生热红外特征、梯度提升树和固定窗口内的相对排序为主，保留绝对强火和密集热斑。第二种方案额外使用光学信息，整体命中较多，仍需在新日期确认收益。在独立评价前固定两个方案的身份。主方案按弱火、云边、总体和一格内命中依次选型，光学对照优先考虑总体与一格内命中。两者都要求满足逐月背景预算。开发检查还要求同格相对物理基线提高至少 10%，一格内、弱火和云边命中均不下降。没有在新场景采用得分更高者充当主方案。

**输入与方法。** 2026 年 3 月复用原日期分组，2024 年 4 月、7 月仅使用前次已完成检验的白天窗口，分别取前 3 天训练、第 4 天校准、第 5 天开发，与下节夜间分组一致。共 42 次扫描、22 个 UTC 日期、74 个窗口和 1,745 个代理事件。39 个训练、15 个校准、20 个开发窗口有 862、909、1,041 个可评参考格次。3 月的历史窗口有多种尺寸，4 月、7 月和实际推理按全盘固定的 128×128 核心加四周 16 格处理。日期和位置复现不等同于独立火场。

- [波段绑定](src/module2/daylight_channels.py)对 42 份原生 2 km 文件登记 SHA-256，总计 10,228,533,320 字节。3 月历史清单只有文件大小、路径和版本等信息，额外从原件复算 C07 归一化数组，全部 74 个窗口与历史热红外缓存逐字节一致。依照[国家卫星气象中心 AGRI 物理量转换说明](https://img.nsmc.org.cn/PORTAL/NSMC/VIDEO/FY4B/20220617/05_AGRI.pdf#page=11)读取 C02、C03、C04 和 C06 的查找表，检查波长、有效范围、填充值、饱和、通道质量和行时。太阳天顶角仅用于判断光学支持。主候选运行时不要求这些附加通道。
- [白天评分](src/module1/daylight.py)保留 26 项热异常、温度变化、观测几何和上下文特征。对数几率评分中，中心占 60%，邻近 3×3 内的最强证据占 40%。再按固定窗口可观测域内的百分位增加有界的补充分数。沿用前一轮强火和密集热斑保护。光学对照加入 6 项特征，用 27×27 环窗、去除中心 3×3 的清洁对照估计短波反射与热红外温差的局地关系。有效邻居不足 24 个、光学缺失或太阳高度过低时回退到热红外。设计参考[静止卫星火点背景估计和太阳反射处理](https://www.mdpi.com/2072-4292/14/11/2655)与 [MODIS 火点算法说明](https://www.modis-fire.umd.edu/files/MODIS_C6_Fire_User_Guide_C.pdf#page=48)。局地回归和权重是本项目开发试验的选择。
- [校准与消融](src/module1/daylight_calibration.py)对每月背景分别估计阈值，取同一预算下最严格的一个。比较 1,000、700、400 和 150 次每百万背景格次，超过强火保护层的阈值不参与选择。主方案 `thermal_rank` 得分严格大于 0.9491637486635467 时告警。校准期三月、四月、七月背景告警分别为 90、4、12 个，上限为 90、9、17 个。光学对照为 `optical_combined`。模型、数据身份、日期、诊断及依赖摘要见[参数文件](results/module1/daylight/model/detector_lock.json)。

**开发集。** 下表来自[130 行工作点比较](results/module1/daylight/model/development.csv)。20 个窗口有 1,041 个参考格次、708 个弱火格次、351 个云边火点和 157,336 个目录背景格次。样本均已用于开发，不能据此宣布独立晋级。

| 方法 | 告警 | 同格 | 一格内一对一 | 弱火 | 云边 | 火点簇命中 / 743 | 背景告警 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原物理基线 | 57 | 8 | 23 | 1 | 4 | 7 | 30 |
| 原白天候选 | 255 | 42 | 72 | 9 | 16 | 21 | 150 |
| 本轮主候选 | 229 | 49 | 78 | 13 | 21 | 27 | 123 |
| 光学对照 | 210 | 53 | 87 | 11 | 25 | 32 | 99 |

排除训练和校准火点及周围一格后，1,000 个参考格次中物理基线、原候选、本轮主候选、光学对照分别命中 5、36、39、43 个。695 个弱火中分别命中 1、9、12、11 个。另以同一批有光学支持的训练和开发像元、每窗取有效像元的千分之一并向下取整，在总告警 142 个时，加入光学特征使相同邻域树模型同格由 25 增到 31，一格内由 38 增到 52，弱火由 6 增到 8。此处的训练域受限，不能与主表中的全域热模型直接相减。

**已用日期与真实 FHS。** [回顾统计](results/module1/daylight/known/pooled.csv)混合训练、校准和开发数据。晴空原生域中本轮主候选同格 61/766，其中弱火 8/450，高纬 46/278，东南亚 15/488，多云东南亚 3/107。背景告警 62/103,798。共同域中实际告警为主候选 171、光学对照 136、FHS 52。按每个核心对齐到 FHS 的告警数后，结果如下。区间按 UTC 日期配对重采样 2,000 次。两条路线都没有建立优于 FHS 的证据。

| 同告警量，751 个共同域参考格次 | 同格 | 一格内 | 弱火 / 441 | 背景告警 | 同格召回差与 95% 区间，百分点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FHS | 25 | 37 | 2 | 5 | 参照 |
| 本轮主候选 | 22 | 33 | 2 | 7 | −0.399 [−1.060，+0.212] |
| 光学对照 | 28 | 35 | 2 | 6 | +0.399 [−0.149，+1.085] |

主候选与各方法的比较见[等告警表](results/module1/daylight/known/equal_alerts.csv)。光学对照按 FHS 告警量的结果见[回放记录](results/module1/daylight/known/audit.json)中的 `optical_at_fhs`。FHS 仅用于对照，未用于训练、改动晴空掩膜或确定实际运行告警数。

<a id="可能晴空补检与下一次白天独立检验"></a>

### 可能晴空补检与原白天检验预案

4 月和 7 月白天共 6,352 个已配准的区域参考格次。原生可评 766 个，CLM 云或可能云 3,908 个，可能晴空 1,612 个，另有 66 个晴空格次不符合其他条件。东南亚 2,259 个参考中有 1,132 个属于可能晴空。[补检试验](src/module1/probable_clear.py)仅接收 CLM=2、DQF=1 且通过原辐射、导航、陆面、行时和耀斑检查的格次，重建原有 CLM=3 域并验证一致。保留云和可能云的排除规则，邻域背景仍须严格晴空。重新配对 S-NPP 和所有置信度的极轨目录，验证旧参考、弱火分类与背景缓冲均未改变。可额外研究的参考格次为 1,381 个，其中高纬 480 个、东南亚 901 个。未加进任何主评价分母。

补检的校准和开发各只有两天，每区各一天。开发期有 166 个参考格次和 18,704 个背景格次。温度匹配法高纬命中 18/98、东南亚 0/68。热红外和光学特征的逻辑回归分别为 19 和 2 个，梯度提升树分别为 34 和 0 个，背景告警合计分别为 3 和 1 个。两种学习方法都只识别到 2/65 个弱火。只作为次要试验保留，不选择分区赢家。[72 行诊断](results/module1/daylight/known/probable_clear.csv)和[补检参数](results/module1/daylight/model/probable_clear.json)记录方法、阈值和样本分组。

**九月新数据计划已停止。以下为历史设计，未执行。** 按已核对的 S-NPP 点表和标称几何预选同月两区，避免使用 8 月夜间检验日期。在 2024 年 9 月 17–25 日每日 UTC 04:00 至 06:30 共 99 次观测中，首三天只用于历史。目标时刻如下，窗口仍由实际到件后的行时与参考点登记。不得依据亮温、云量、FHS 或候选结果换窗。

| 区域和 UTC 时刻 | 20 日 | 21 日 | 22 日 | 23 日 | 24 日 | 25 日 |
| --- | --- | --- | --- | --- | --- | --- |
| 高纬 | 05:00 | 06:15 | 06:00 | 05:45 | 05:30 | 05:00 |
| 东南亚 | 06:15 | 06:00 | 05:45 | 05:15 | 05:00 | 06:15 |

[白天评价入口](src/module2/daylight_benchmark.py)与夜间共用最低覆盖检查、固定阈值三项检查、同告警数 FHS 判定和按日期配对的不确定性估计。另排除 2,648 个已用参考位置及相邻一格作敏感性分析。预注册和恢复均核验本地 Git 提交中登记表的字节。光学对照以及可能晴空的结果分开报告，不改变主候选的晋级结论。

### 夜间热异常与梯度提升树

**当前结论是保留原生物理基线，用物理特征与机器学习结合的夜间候选进入下一次独立检验。** 白天沿用原锁。在前次未通过的夜间检验中，高纬同格命中从物理基线的 487 个降到 330 个。漏掉的参考格次中有 213 个同时被物理基线和自适应热异常方法检出。在两区直接把这类格次补回，夜间同格命中会由 406 增到 638，背景告警也从 189 增到 393，超出本批可接受的 323 个。需要改善排序。

**数据用途有变化。** 上次检验已于本地提交 `e4eda9a` 结束并公开结果。4 月、7 月的夜间数据从此进入开发池，不能再作为新方法的独立证据。[提取器](src/module2/diagnostic_samples.py)要求有原登记、完成凭据和未改变的公开计分表，逐核心恢复候选及参考支持，检查以往计数。新拟合另核对 40 个核心的逐格参考位置，锁定缓存、检查点和云掩膜摘要。把竞争扫描范围扩到目标行时前后 900 秒，80 个昼夜扩窗内高置信 VIIRS 1,272 格次和 MODIS 196 格次的分配均无变化。目录覆盖边界实际向内收缩一格。

| 阶段 | 2026 年 3 月 | 2024 年 4 月 | 2024 年 7 月 | 夜间窗口 |
| --- | --- | --- | --- | ---: |
| 训练 | 原训练日期 | 26–28 日 | 5–7 日 | 45 |
| 校准 | 19–20 日 | 29 日 | 8 日 | 17 |
| 开发选型 | 23–25 日 | 30 日 | 9 日 | 18 |

25 个 UTC 日期共 5,607 个参考格次和 2,121 个代理事件。日期与短时代理事件分组隔离，持续火场可跨日。训练只用训练日期，选型会受到已知场景的启发。参考由 S-NPP VIIRS 提供，MODIS 和高置信 VIIRS 各自另计。没有与极轨记录配对的背景告警可能是真实漏标，不能直接当作地面误报。完全遮云的位置不参与有效域检出率。

[评分](src/module1/night_consensus.py)使用 C07、父格长波温度和温差、历史温度变化、环形背景标准化热异常、邻域热像元比例及观测条件等 25 项特征。既不使用经纬度、日期、参考火点或 FHS 作为预测变量，也不对云下火点作推断。采用 90 轮直方图梯度提升树和逻辑回归等方法，在校准日期拟合固定阈值。比较图像网络及以前保留的检测器。初次按合并背景校准的模型在全部已知高纬夜间窗口产生 316/155,188 个背景告警，见 `f250bd8`。现改为对 3 个月分别校准，取三个阈值中的最大值，每月允许上限为每百万背景格次 700、500、300 或 150 个。只在各月开发背景告警率均不超过 0.1% 的候选中优先保留同格命中数高的组合。保持物理基线原阈值。

在[93 行开发对照](results/module1/night_consensus/development.csv)中选中 `boosted_ring_z_1`，把环形热异常加到树模型的对数几率评分上，严格大于 2.6153785506421467 时告警。以下为 **开发结果**。物理基线和新方法实际告警总数分别为 721、519。

| 18 个开发窗口 | 物理基线 | 夜间候选 |
| --- | ---: | ---: |
| 同格命中 / 1,355 | 143 | 268 |
| 一格内一对一命中 / 1,355 | 167 | 330 |
| 弱火同格命中 / 983 | 41 | 97 |
| 云边同格命中 / 592 | 48 | 105 |
| 检出火点簇 / 534 | 48 | 60 |
| 背景告警 / 176,216 | 536 | 118 |

**重复位置会影响结果。** 在选型后排除训练和校准参考位置及其周围一格，同格命中为 68/525，基线 48/525。弱火 29/453 对 19/453。排除五格后为 59/378 对 44/378。各距离的背景、邻域和火点簇结果见[锁定文件](results/module1/night_consensus/detector_lock.json)的 `development_sensitivity`。距离按 2 km 原生网格切比雪夫距离计算，斜视下不等于固定的地面千米距离。

**4 月和 7 月的回顾诊断混合了训练、校准和开发日期。** [分层表](results/module1/night_consensus/known/pooled.csv)中高纬背景告警 152/155,188，东南亚 75/168,267。东南亚多云子集同格 13/174，基线 9/174。与物理基线按每个核心告警数对齐后，新方法命中 650 个，基线 542 个。与 FHS 在共同域对齐到 133 个告警后，新方法同格 98 个，FHS 96 个，一格内 129 对 126，弱火 13 对 15，背景告警 3 对 4。日期配对自助法的同格召回差为 +0.041 个百分点，95% 区间为 −0.074 至 +0.136 个百分点。样本已经参与开发，差异也未排除零，不能宣称超越 FHS。[同告警量对照](results/module1/night_consensus/known/equal_alerts.csv)和[回放凭据](results/module1/night_consensus/known/audit.json)保留完整计数。

<a id="下一次夜间独立检验"></a>

### 原夜间独立检验预案（已停止补数）

八月新数据计划已停止，以下保留原设计。按现有极轨记录和标称几何选择同月两地区，避免把月份和地区完全混在一起。2024 年 8 月 5–13 日每天 UTC 16:30 至 19:15 每 15 分钟一次，共 108 次，最后一景结束于 19:29:59。最早目标需向前 60 分钟的四个时刻，最晚目标需后一景以判定参考归属。前 3 天仅提供历史。不再执行下载或补单。

| 区域和 UTC 时刻 | 8 日 | 9 日 | 10 日 | 11 日 | 12 日 | 13 日 |
| --- | --- | --- | --- | --- | --- | --- |
| 高纬 | 19:00 | 18:30 | 18:15 | 18:00 | 17:45 | 19:00 |
| 东南亚 | 17:30 | 18:45 | 18:30 | 18:15 | 17:45 | 17:30 |

[检验程序](src/module2/night_benchmark.py)按每个地区和时刻预选最多三个参考富集核心和一个邻近空目录对照。只按时钟、目录和几何预选，不能根据亮温、云量、FHS 结果或得分选窗。8 月 12 日两地同一时刻合并为一次扫描。登记时绑定数据、参数、程序和导航摘要，先在本地 Git 提交窗口清单，计分和恢复时核对该提交的文件字节。无可用参考、背景不足、整窗双通道零值和对照缺失均保留记录，禁止评分后换窗。

下列样本量要求是本次新增的最低覆盖检查，尚无统计功效保证。每区需要至少 4 个有参考点的日期、2 个存在可评背景的对照日期、100 个参考格次及 25,000 个背景格次。原生域按既定三项物理基线条件晋级，另报排除已用 4,027 个夜间参考位置及附近一格的结果。FHS 比较单独判断，限定共同可评域、所有已计分核心匹配相同告警量，要求同格更多、一格内不下降、背景告警不增加，且按日期配对的同格召回差 95% 区间下限大于零。即使满足，也只说明当前选样范围的结果。保留全部原生对照，不再等候八月数据。

### 候选设计和已完成的开发复核

前轮在白天按整窗百分位筛选，密集火区出现告警数量受限的问题。本轮将独立的绝对热峰通道与学习补检并行。按既有物理规则用 C07 及父格 C07−C13 检查绝对高温，日间另保护 5×5 邻域中有多个独立支持格且本格温度、光谱差及局地对比均较强的热点。保护分支保留超出阈值的幅度。其余格次叠加局地中位数、稳健尺度、时间变化和邻域证据，按校准背景剩余预算设补检阈值。只有这部分的白天补检使用百分位，夜间使用稳健标准化。缺少常规背景时另在 27×27 环窗内比较合格晴空对照，不放宽中心云掩膜。完全遮蔽的火源不可评价。

程序只读取 2026 年 3 月 1–16 日训练、19–20 日校准、22–25 日开发复核。共 36、16、22 个窗口时次，按同一时刻或 30 分钟内相邻格重建 1,629 个代理簇，无跨组簇。额外的区域样本也纳入检查。开发时探索了多个局地评分、邻域密度和阈值组合，开发复核只用于筛选。最终[锁定表](results/module1/local_evidence/detector_lock.json)记录白天 234、夜间 117 个正式对照。白天选定密集区保护和按排名补检，夜间选定绝对温差保护和标准化补检，另分别预留 50 和 5 次/百万的扩窗补检校准预算。

| 开发复核 | 上轮同格 | 本轮同格 | 一格内 | 弱火同格 | 本轮背景告警 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 白天 | 31/913 | 33/913 | 58/913 | 9/640 | 128/133,846 |
| 夜间 | 46/220 | 51/220 | 61/220 | 25/179 | 117/120,776 |

校准与早期开发样本沿用其原窗口尺寸。对外推理和新检验按全盘原点锚定的 128×128 格核心区运行，每边加 16 格上下文，区域限定在评分前固定，最终只输出核心区与请求范围的交集。分块不依赖请求裁窗起点。盘缘受原有辐射与定位质量条件限制，保留未覆盖记录。在已使用的 2024-03-27 06:45 UTC 场景，整窗 31 个候选与左右两块 17 和 14 个候选逐条相符，跨缝裁窗内 25 个候选的行列、行时、位置和分数也全部一致。见[复核记录](results/module1/local_evidence/inference_example/summary.json)。这只验证推理一致性，不能代替性能检验。

### 新季节检验的预先约定

选择两个与以往检验分离的月份。东南亚 2024-04-23 至 30 日和高纬 2024-07-02 至 09 日的两档 L1 使用每日有限过境时段。各段前三天提供历史，后五天每天选一次白天和一次夜间扫描。检验时间按 S-NPP 参考点、行时、日夜和几何预选，禁止根据当前亮温、云量、FHS 判定或模型命中择优。优先用最多三个参考格密集的核心区，在可用时加入一个全扩窗没有配准参考点的邻近对照。零正例、空支持和不可用观测分别记录。密集组按预选参考不少于 100 格另报。点表预筛的单点弱火估计不作为正式分母。正式弱火按同平台、同分钟、同格去重聚合的 FRP 小于 10 MW。多云按有效 CLM 中云和可能云合计占比至少 40%。

主评价在原生有效域合并同一相位的所有登记核心，按扫描拼接参考和告警坐标，跨核心边界进行一格内一对一匹配。高纬定义为纬度 ≥50°N，东南亚采用原区域矩形。每个相位须在两地均有正例及背景支持，合并背景告警率 ≤0.1%，相对同口径物理基线的同格命中增加 ≥10%，一格内命中不下降。分母或基线同格为零则该相对增益不可估计。原生对照保持原阈值。FHS 只在 DQF=0 且代码为 10 或 100 的共同域比较。另在每个核心内按对照实际总告警数截取候选评分，按行列稳定处理并列分数，标明无法达到同样告警数量的核心。此诊断衡量同工作量下的排序能力，不调节主阈值。真实背景误报仍需独立无火核验。

同一日期内的窗口共同重采样，2,000 次配对自助法估计检出率差值的 95% 区间。日期不够或分母为空时明确不可估。持续火场可能跨日，区间不能解释为完全独立事件的置信范围。4 月和 7 月只承担检验和相应的因果历史，不接触 3 月训练、校准和开发日期。区域可能跨月复现，不主张空间完全独立。

### 跨季节独立结果和判断

**白天达到相对物理基线的晋级门槛，夜间没有达到。继续保留全部原生对照。** 本地提交 `f030e92` 在评分前锁定[程序和模型](results/module1/local_evidence/detector_lock.json)、[同场文件及哈希](results/module1/local_evidence/inventory.json)、[日期、核心区与验证规则](results/module1/local_evidence/windows.json)。以文件配对和时间、几何信息选出 10 天、20 次扫描、80 个核心区。每个相位在高纬和东南亚均为 15 个参考点富集核心及 5 个邻近对照。23 个核心没有原生可评正例，其中 8 个没有合格像元。均保留原登记。资料包含 3–7 天同名义时次历史，11 次扫描的前一小时有四帧，另 9 次有一至三帧。FIRMS 表所覆盖的十国用 [Natural Earth 国家边界](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/)近似，排除外边界一格。另有 35,696 个原生合格格次和 169 个候选落在此评价范围外，不视为负例。

下表按 **同格命中 / 一格内一对一命中 / 背景告警** 给出各相位的原生域结果。弱火按 FRP < 10 MW。方法名称与 CSV 的键相对应。数值仅限这次抽取的窗口，不能解释为全盘检出率。

| 方法 | 白天 766 参考、103,798 背景 | 白天弱火 / 450 | 夜间 4,916 参考、323,455 背景 | 夜间弱火 / 3,477 |
| --- | ---: | ---: | ---: | ---: |
| 物理基线 `baseline` | 17 / 21 / 61 | 2 | 542 / 708 / 423 | 141 |
| 早期锁定 `earlier` | 20 / 26 / 58 | 1 | 530 / 674 / 265 | 163 |
| 上轮热异常 `thermal_context` | 30 / 53 / 74 | 6 | 307 / 401 / 80 | 88 |
| 混合方案 `mixed` | 57 / 87 / 222 | 11 | 105 / 120 / 5 | 11 |
| 自适应热异常 `adaptive` | 56 / 88 / 223 | 11 | 771 / 1,035 / 1,099 | 236 |
| 图像 U-Net `image_unet` | 30 / 42 / 64 | 4 | 393 / 541 / 307 | 94 |
| 本轮候选 `candidate` | 29 / 52 / 81 | 5 | 406 / 544 / 189 | 140 |

- 白天同格召回率从 2.22% 增至 3.79%，相对增加 70.6%，绝对增加 1.57 个百分点。按日期配对重采样的 95% 区间为 +0.47 至 +3.19 个百分点。候选背景告警率 0.0780%，物理基线 0.0588%。候选比上轮热异常少命中 1 格且多报 7 个背景格，不能据此主张全面改善。
- 夜间从 11.03% 降到 8.26%，相对下降 25.1%，绝对下降 2.77 个百分点，95% 区间为 −4.97 至 +1.31 个百分点。候选背景告警率 0.0584%，物理基线 0.1308%，后者已超出本轮目标。按锁定条件仍须如实报告未通过。夜间已测试且不超背景限额的方法中，早期锁定方案有明显的保留价值。
- 高纬夜间从物理基线 487/3,356 降至 330/3,356，背景告警从 327 次降至 76 次。东南亚夜间从 55/1,560 增至 76/1,560，弱火从 23/1,469 增至 47/1,469。其中多云组仅 3 个核心，本轮 5/174，物理基线 9/174。东南亚多云白天 7 个核心，本轮 1/107，物理基线 0/107。不能把局部总体改进等同于多云改进。
- 昼夜匹配的高置信 MODIS 参考分别有 2、79 格，本轮命中 1、28，物理基线 1、44。MODIS 只作辅助检查，没有与 VIIRS 正例相加。按实际扫描配准后，白天 6,352 个目录格次中有 3,908 个落入云或可能云，最后 766 个进入原生评价。夜间相应为 5,665、737、4,916。剩余差额还包含可能晴空、质量和观测几何筛选。

### 官方产品与相同告警数量

业务产品只在共同有效域比较。白天 751 个正例，本轮报 156 个候选、命中 29 个、背景告警 80 次，FHS 报 52 个、命中 25 个、背景告警 5 次。夜间 4,885 个正例，本轮报 974 个、命中 405 个、背景告警 183 次，FHS 报 133 个、命中 96 个、背景告警 4 次。直接比较命中数受到工作量差异影响。

| 对照和相位 | 各自总告警数 | 本轮同格 / 对照同格 | 本轮一格内 / 对照一格内 | 本轮背景告警 / 对照背景告警 |
| --- | ---: | ---: | ---: | ---: |
| 物理基线，白天 | 91 | 18 / 17 | 28 / 21 | 42 / 61 |
| 物理基线，夜间 | 1,193 | 545 / 542 | 715 / 708 | 234 / 423 |
| FHS，白天 | 52 | 19 / 25 | 32 / 37 | 11 / 5 |
| FHS，夜间 | 133 | 85 / 96 | 115 / 126 | 6 / 4 |

各核心按对照的实际告警数对本轮评分作截取，本轮所有核心均有足够排序支持。与 FHS 相同工作量时，本轮昼夜同格命中均较低。与物理基线相同工作量时，白天和夜间同格只多 1 和 3 个，按日期配对的差值区间都包含零。此处使用比较对象的实际告警数作离线排序诊断，不能把这些结果直接当成可部署阈值。下一轮重点区分高纬热峰漏检、少数云边背景告警集中与真实弱火信号不足，保留独立未见日期做验收。

[跨季对照图](results/module1/local_evidence/seasonal_comparison.png) · [逐扫描统计](results/module1/local_evidence/seasonal/per_scan.csv) · [区域和分层统计](results/module1/local_evidence/seasonal/pooled.csv) · [等告警数比较](results/module1/local_evidence/seasonal/equal_alerts.csv) · [窗口质量、日期区间与文件指纹](results/module1/local_evidence/seasonal/audit.json) · [候选位置](results/module1/local_evidence/seasonal/candidates.csv)

### 后续评估超分增益的协议

在原生目标验收后，先冻结原生模型、可用观测时刻、校准预算、核心位置、曝光掩膜、极轨参考与事件归属。在未用于选型的新日期同时运行原生 2 km、常规插值、超分三个条件，使用同一官方 4 km 辅助通道、2 km 输出、质量条件、时空配准、模型容量与训练预算。禁止用测试火点选择超分权重或场景。共同域按三者都可用的格次取交集，同时单列各自失去的覆盖。与原生和插值分别做配对比较，主报相同背景告警约束下的同格和一格内增量，另报相同总告警数、弱火、高纬、多云与云边、密集场景、耗时和显存。图像重建质量只用于辅助解释。此处只是评测约定。

## 原生热异常和弱火检验

**当前决策是继续优化原生 2 km 检测，保留物理基线，不将本轮候选替换为业务主算法。** 新方法在开发复核中找到更多火点，换到新日期后白天漏检增加，主检验中的弱火仍然难以定位。超分辨率保持待评估状态。

### 模块 1 实现和锁定

[热异常识别](src/module1/thermal_context.py) 保留原生 C07 和 4 km 父格 C13，用邻域中位数和中位绝对偏差衡量中心的热异常及局部光谱差，再结合前一小时 4 帧的有效温差、升温、邻近热源和历史温度。计算相邻热异常时移除中心，避免孤立热点为自己增加邻域证据。中心本身必须有正热异常。缺少有效观测的历史帧不给持续信号加分。云内像元不进入检测域。

按昼夜分别拟合 10 个物理特征的类别平衡逻辑回归。仅使用 2026 年 3 月的 36 个训练窗口时次，白天 452 个、夜间 249 个参考格次。16 个窗口用于校准，22 个窗口用于开发复核。首先在开发数据上探索热异常组合、分位数和邻域调整。保留 7 条打分路线和 13 档校准预算，共每个相位 91 个对照。开发复核在多次探索和选型中反复使用，表现可能偏乐观。

锁定时白天选择邻域评分在场景内的百分位，夜间选择按场景中位数和第 95 百分位差标准化的评分。两者均使用本格 55% 与 3×3 局部最大值 45% 的组合。检测时不读取参考点、事件号或 FHS。开发复核中，白天同格从上轮混合方案 16/913 提高到 31/913，背景告警由 100 增至 127，分母 133,846。夜间从 39/220 到 46/220，背景告警从 97 增至 112，分母 120,776。夜间只在 3 个窗口有命中。

本地提交 `19e49de` 在计分前保存了[参数与开发对照](results/module1/thermal_context/detector_lock.json)、[窗口和判定标准](results/module1/thermal_context/windows.json)，以及[检验程序](src/module2/thermal_transfer.py)。先选定 19 个主窗口，因 2026 年地理避让后样本少，在打开目标影像计分前另加 9 个允许地点重复的日期补充窗口。已核对两次登记的主窗口逐项一致。所有阈值保持不变。预选利用 VIIRS 目录、行时、观测角和较早日期的云况，样本偏向火点密集地区。此前已对 2024 年部分夜间资料做过覆盖检查，不能把整个 2024 年 3 月视为从未查看的月份。

### 新日期和区域结果

下表使用原生可评域。单元格为 **同格命中 / 一格内一对一命中 / 背景告警**，列内的参考和背景分母按行给出。2024 年用 S-NPP，2026 年用三个 VIIRS 平台。不同年份、主检验与日期补充各自汇总。背景告警是目录排除后的负担，不能直接解释为误报。

| 样本 | 窗口 | 参考 / 背景 | 物理基线 | 上轮混合 | 本轮候选 | 本轮弱火命中 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024 白天主检验 | 10 | 330 / 39,545 | 5 / 9 / 44 | 4 / 8 / 44 | 3 / 9 / 26 | 0/223 |
| 2024 夜间主检验 | 6 | 14 / 18,633 | 3 / 4 / 24 | 0 / 1 / 0 | 3 / 4 / 0 | 0/10 |
| 2026 白天跨区域 | 2 | 1 / 316 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 0/1 |
| 2026 夜间跨区域 | 1 | 2 / 1,286 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0/2 |
| 2024 夜间日期补充 | 1 | 9 / 14,519 | 0 / 0 / 35 | 0 / 0 / 0 | 0 / 0 / 2 | 0/9 |
| 2026 白天日期补充 | 4 | 1,165 / 26,289 | 79 / 168 / 25 | 62 / 125 / 59 | 21 / 31 / 15 | 2/747 |
| 2026 夜间日期补充 | 4 | 295 / 19,868 | 13 / 16 / 6 | 1 / 2 / 0 | 7 / 7 / 0 | 5/285 |

主验收按年、昼夜分别判定，要求背景告警率 ≤0.1%、同格命中相对物理基线至少提高 10%、一格内命中不下降。2024 两个分支都未达到同格目标。2026 两个分支的基线命中均为零，且可评参考合计仅 3 个，未判定相对提升。相同预算约束不保证实际告警数相同。6 个窗口没有可评参考，其中 3 个没有合格像元，仍保留在逐窗记录中。

- **时空边界**。2024 年用 03-20 至 03-24，避开已回放的五场与高纬夜间补查窗口，允许不同日期复用地点。16 个主窗口中 15 个与此前登记的 2026 年位置有交叠，主要回答日期迁移问题。2026 年 03-26、03-27 的 3 个主窗口避开已用训练、校准、开发和登记的验证位置，只覆盖东南亚白天与高纬夜间。补充窗口不用于主验收。
- **高纬和多云**。2024 年高纬白天本轮 0/27，背景告警 25/21,303，即 0.117%，超过目标。高纬夜间无可评正例。东南亚白天本轮 3/303，与上轮同格命中相同，背景告警从 15 降至 1。云量至少 40% 的东南亚白天主窗口本轮 0/39，含 32 个弱火格次。评价只覆盖多云区域内仍可见的像元。
- **FHS**。限定共同有效域后，2024 年主检验白天本轮 3/323，官方 FHS 7/323，背景告警分别为 26 与 3，分母 38,041。夜间本轮 3/14、FHS 0/14，背景告警均为 0/10,452。高纬夜间缺少正例，夜间命中均来自东南亚。不能据此宣称整体超过 FHS。
- **上轮五场复测**。在[原有窗口](results/module1/thermal_context/known_windows.json)上，东南亚夜间从 4/495 到 8/495，弱火从 3/489 到 5/489。但高纬白天从 5/67 到 2/67，东南亚普通白天从 7/549 到 5/549，多云白天从 3/258 到 2/258。高纬夜间缺共同判定。这部分只用于[同场复核](results/module1/thermal_context/known/per_scan.csv)，未用于调参和主验收。

[对照图](results/module1/thermal_context/thermal_transfer.png) · [按窗记录](results/module1/thermal_context/transfer/per_scan.csv) · [分组结果](results/module1/thermal_context/transfer/pooled.csv) · [质量和验收](results/module1/thermal_context/transfer/audit.json) · [127 个候选点](results/module1/thermal_context/transfer/candidates.csv)

### 漏检归因与云边补检

对已参与选型的 22 个开发窗口逐格重建弱火标签。按最近行时对应的同平台、同分钟聚合 FRP 小于 10 MW 划分。下表是互斥的筛选步骤，仅分析进入原生可评域的参考格次。已有背景但同格温差不为正，也可能涉及参考定位、混合像元或时间差，不能直接归因于空间分辨率。

| 开发弱火 | 缺邻域背景 | 温差不为正 | 其他筛选排除 | 未过评分阈值 | 同格命中 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 白天 | 67 | 231 | 166 | 167 | 9 | 640 |
| 夜间 | 55 | 50 | 0 | 53 | 21 | 179 |

122 个缺背景弱火格次中 119 个位于云边。对缺背景或不具备正温差的 403 个格次，仅 81 个在相邻一格找到 ≥1.5 K 的正温差。时间序列、背景匹配与定位需要分别核查，单纯放宽中心阈值不会恢复全部信号。[逐窗筛选表](results/module1/thermal_context/development_screening.csv)

[云边补检](src/module1/cloud_recovery.py) 仅处理原本合格晴空、但空间背景不足的像元。把背景搜索扩大到 27×27，排除中心 3×3，比较两种方案。第一种只用满足云缓冲条件的完整父格，第二种匹配 4 km C13 亮温差不超过 3 K 的晴空对照。两种都要求至少 16 个背景格，C07 温差和光谱差均为正。把校准告警预算在主评分和补检之间分配。每个相位试验 11 个预算和两种方法，并保留原组合。

开发数据上，扩大清洁背景窗口的白天组合为 950 + 50 次/百万，命中从 31 提至 32，弱火仍为 9，背景告警从 127 降到 125。夜间为 250 + 5 次/百万，命中从 46 提至 48，弱火从 21 提至 22，背景告警从 112 增至 117，约 0.097%。夜间补检校准样本不足以允许 1 次告警，采用严格大于校准背景最大值的阈值，对极值较敏感。对照中温度匹配夜间预留 150 次/百万时，虽检出 25 个弱火，背景告警达 238 次，超出目标。完整[开发对照表](results/module1/thermal_context/cloud_recovery.csv)包含所有 46 组结果。该扩展尚未在独立样本验收，未并入已锁定检测器。

### 后续方向与复算

1. 白天百分位阈值约 0.998057，分数没有并列时仅允许约 0.194% 的可评像元触发告警。03-26 东南亚白天日期补充窗口有 12,828 个合格像元和 710 个参考格次，实际只报 25 个候选。下一步先保护稳定的绝对热峰，让相对排名只用于弱信号补检。固定窗口和区域定义，测量裁窗和拼接对同一像元的影响。
2. 云边优先检验较宽的清洁背景环窗。对真实温差不为正的弱火，单列行时差、热源聚集、前序晴空观测和 4 km 父格响应。高纬度单独检查冷地表、观测角和整窗异常。补齐未参与筛选的日期与区域后再检验。当前窗口不能再用于独立选型验证。
3. 按 [README](README.md) 定义本机路径。保留已有的 `$base`、`$run`、`$refs`、`$out`、`$cloud` 和 `$archive`。复算以下步骤会生成新的临时产物，避免覆盖已保存的首次结果。算法推理可直接用 README 中的单独命令。

```powershell
$t = Join-Path $env:TEMP ('thermal-check-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$source = Join-Path $root 'results\module1\thermal_context'
$reg = Join-Path $root 'results\module1\equal_alarm_holdout\fhs_phase_holdout_preregistered.json'
& $py -B -m module1.thermal_context @base --samples "$refs\data\regions" --profile "$t\detector_lock.json"
& $py -B -m module1.report_native $t --screening --refs $refs --cloud-dir $cloud
$argsTransfer = $base + @('--profile',"$t\detector_lock.json",'--drop','G:\01_FY卫星档案\初始下载',
    '--targets',"$refs\firms_202403_targets.json",'--registration',$reg,
    '--modis-zip',"$HOME\Downloads\DL_FIRE_M-C61_860236.zip",'--modis-windows',"$refs\modis_compact.json",
    '--support',"$run\fhs_202403\support.json",'--plan',"$t\windows.json",'--output',"$t\transfer")
& $py -B -m module2.thermal_transfer @argsTransfer --register
& $py -B -m module2.thermal_transfer @argsTransfer
& $py -B -m module1.report_native $t --thermal
```

如需复测上轮五场，使用仓库内原先锁定的 `$source\detector_lock.json` 和 `$source\known_windows.json` 作为 `--profile` 与 `--plan`，另传一个空缺的 `--output` 路径，直接运行评价，不传 `--register`。原生单独推理校验当前打分源码和土地包。跨年检验另校验依赖源码、历史锁和样本登记。检查环境或上游版本变化时应复算小窗并对照候选坐标及分数。

## 上轮原生算法路线对照和区域外检验

本轮先用原生 2 km 检测解决高纬度、云边和迁移问题。模块 1 提供推理、判据与阈值。模块 2 管理参考点、时空聚类、切分、区域登记和遗漏统计。2026 年 3 月 28、30 日此前已开放的六个窗口不参与本轮选型和新检验。2024 年产品对照是另一项外部检查，按实际到件状态单列。

**检验前约定。** 分别统计白天与夜间。主对照为按同批校准背景 0.1% 限额确定的原物理评分（白天物理规则，夜间局部热峰）。新方案的合并背景告警率须不超过 0.1%，同格命中相对该对照至少提高 10%，且一格内一对一命中不下降。物理对照为零时只报告绝对变化；零参考、零背景不评价。同一批观测另与原始试运行阈值、上轮锁定方案分别比较。该数值目标是本轮工作假设，不能替代正式业务验收。

1. 复用 36 个训练窗口时次，用两个相同随机种子和相同切片序列训练图像输入 U-Net 与 Swin 混合 U-Net，另训练影像邻域随机森林。输入仅为 C07、C13 归一化亮温与可用标志。所有模型沿用相同质量、云和地表筛选。图像网络与物理特征网络共享损失和采样策略。
2. 遥感路线加入两档清晰邻域环窗，对中心 3×3 以外的 11×11 或 21×21 区分别估计热背景。邻域不足 16 格不补值。用历史、光谱或短时证据约束大观测角增益，云边证据不足时降权。另比较加入物理特征的像元学习、图像网络和混合打分。两阶段补检保留旧候选优先级，增加经热异常和模型共同支持的候选，不限制总告警数。
3. 旧开发窗口之外，另加 4 个区域校准窗口、4 个区域开发复核窗口。按 0.005%、0.01%、0.025%、0.05%、0.1% 五档校准背景预算锁阈。以开发复核合并背景告警率不超过 0.1% 为先，依次比较同格命中、一格内命中、命中的参考簇和背景告警数。单独列出所有分支在相同 0.1% 校准预算下的表现。后续一小时参考火点的邻域覆盖仅作离线诊断，不改变标签、推理与主评价分母。
4. 新区域按 [主登记表](results/module2/regional_windows.json) 的 8 个窗口及 [补充登记表](results/module2/regional_replicates.json) 的 6 个窗口作检验。所有测试点来自 03-29、03-31，空间窗口彼此及与已使用的训练、校准、开发和前一轮六个验证窗口不重叠。预选只用独立目录、导航几何、扫描时钟、产品文件名与较早开发日云况。先锁定，再读取目标影像，按原样报告全部结果。
5. 高纬限北纬 50° 及以上；东南亚用 95–130°E、10°S–23.5°N 矩形近似，不等同于行政边界。多云按当地有效 CLM 检索中云和可能云合计占比 ≥40% 报告。可评价格限定官方晴空、DQF 有效、内陆及辐射合格。紧邻非晴空 4 km 格的晴空子像元为云边。参考点被云遮挡而无法评价的格次数单列，不能声称能穿透厚云。

### 新区域的实测结论

**建议沿用物理判据作为可解释主干，把学习模型作为可分别核验的补检、排序和云边判断模块。** 本轮没有一条路线同时证明了昼夜均达到预定目标。图像网络在部分白天样例多找到了火点，也明显增加了告警。只在开发复核上选择最优阈值，难以保证换到新地区后告警量稳定。

本地提交 `8a494de` 在目标影像计分前锁定新方案，参数 SHA-256 为 `70e3603689b87098b2c154bc954aaead5664efa0e68bfe762a052513744b7018`。没有读取旧六窗结果进行本轮调参，也没有根据新窗口表现重新挑选模型。合并结果按分子、分母各自求和，所有方法共享每个窗口的可评价域。共 14 个窗口时次、53,091 个有效格次、52,118 个背景格次，主参考为 VIIRS 标称或高置信度植被火。1 格内指切比雪夫距离不超过 1 格的一对一匹配。两天、非随机选取的窗口不能支持全年推广或统计显著性结论。

| 开发期选定的对照 | 白天同格 / 一格内，分母 67 | 白天背景告警，分母 26,310 | 夜间同格 / 一格内，分母 42 | 夜间背景告警，分母 25,808 |
| --- | ---: | ---: | ---: | ---: |
| 同一 0.1% 校准预算的物理基线 | 2 / 2 | 36 | 6 / 8 | 43 |
| 直接图像学习，两路均为 U-Net | 8 / 9 | 257 | 1 / 2 | 0 |
| 自适应遥感模块 | 3 / 3 | 44 | 7 / 10 | 26 |
| 物理特征学习，白天 U-Net、夜间逻辑回归 | 2 / 4 | 155 | 4 / 4 | 0 |
| 上轮锁定方案 | 2 / 3 | 18 | 4 / 6 | 9 |
| 本轮锁定混合方案 | 3 / 4 | 49 | 3 / 4 | 0 |

开发期共有 36 个训练、16 个校准、22 个复核窗口时次。本轮白天两阶段方案在开发复核中为 16/913，背景告警 100/133,846。夜间融合方案为 39/220，背景告警 97/120,776。迁移到新地区，白天虽多命中 1 个，但 49/26,310 = 0.186% 超过 0.1% 限额。夜间虽没有背景告警，同格命中却从基线的 6 个降至 3 个。各方法按各自开发期阈值运行，不能把不同告警负担下的命中差直接归因于模型结构。完整相同 0.1% 校准档比较见表中 `*_1000` 对照行，例如纯图像 U-Net 在该档夜间命中 4/42，背景告警 52/25,808。上方夜间直接图像学习行使用开发选定的更严格档位。

- **高纬度。** 北纬 50° 以上白天可评 15 个参考格次，本轮命中 3 个、背景告警 34/16,116；纯图像方案命中 4 个、背景告警 230/16,116。夜间可评 24 个，本轮命中 3 个，遥感模块对照命中 7 个且有 26/10,446 个背景告警。角度响应、背景温度与样本构成都可能影响迁移，本组数量不足以确定通用阈值。
- **东南亚。** 白天原始目录 151 格次，筛选后 52 个可评价，夜间 29 个中 18 个可评价。本轮锁定混合方案在两个分支都没有同格命中。只看云量 ≥40% 的窗口，白天目录 15 格次中 12 个在云或可能云中，最终 0 个可评价；夜间 18 个可评价，全部为 FRP 低于 10 MW 的弱火。不能把没有分母记为检出率 0%。两区合计云边参考白天 32、夜间 20 个，本轮无同格命中。
- **目录时效。** 在夜间开发复核固定 0.025% 校准档的逻辑回归中，117 次背景告警有 111 次位于同一观察窗随后 60 分钟内参考格次本格或邻格。锁定候选相应为 92/97。时间跨度内可能有持续热源或火情变化，不能证明提前检出。该诊断未修改任何参考、分母或告警。
- **参考粒度。** 原 66 个开发窗口时次的 2,705 个 VIIRS 火格按行时复核完全一致。相邻 1 格且扫描相差至多 30 分钟的连通分组得到 1,601 个代理簇，训练、校准、开发复核分别为 379、545、677 个，113 个跨越多帧。没有跨切分重复的格次或连通簇。独立结果按帧内 8 邻接分组，白天 49 簇命中 2 簇，夜间 32 簇命中 2 簇。这些均为代理定义。

[区域图](results/module1/physics_comparison/regional_comparison.png) 中实心点与空心点分别为同格与一格内命中率，告警量按每千个背景格次计算。各方法的选择记录、预算、阈值及分母见 [锁定表](results/module1/physics_comparison/detector_lock.json)、[逐窗表](results/module1/physics_comparison/regional_evaluation/per_scan.csv) 和 [区域汇总](results/module1/physics_comparison/regional_evaluation/pooled.csv)。每个网络的两个种子平均后再判定，图中没有将种子或邻近火点当作统计独立重复。未做显著性检验。

### MODIS 补充诊断和 2024 年参考表

14 个 VIIRS 窗口没有共同有效域内同时匹配的高置信 MODIS 参考。按 MODIS 过境时间另选目标，不使用原年度点表以外的影像值选窗。原尺寸窗口与已有区域冲突，保留[无可用窗口的清单](results/module2/modis_windows.json)。改用 96×96 格后，[补充登记](results/module2/modis_compact.json)有 5 个可选时次，仍然与开发样本和既有检验区分离。用同一锁定检测器检测，未重新选模型或阈值。5 个有效高置信参考格次中，候选同格命中 2 个、一格内 5 个，物理基线分别为 3 与 5 个。相同 6,740 个背景格次上候选与基线告警分别为 2 与 28 个。样本太少且窗口变化可能影响排序，只作[补充诊断](results/module1/physics_comparison/modis_evaluation/modis.csv)。

2024 年外部对照用 [NASA FIRMS 年度点表](https://firms.modaps.eosdis.nasa.gov/download/)，本地临时副本共 20 份，含 10 个国家或地区的 S-NPP VIIRS 与 MODIS。三月原始记录分别为 312,394 和 50,656 行，含所有置信度和类型，没有作为独立事件数使用。原件位置、哈希和估算时次见 [2024 年候选产品表](results/module2/firms_202403_targets.json)。长期数据以用户指定的 node1 与 node11 档案为准。节点未连通，尚未验证是否同版本；本机临时副本不能代替节点归档状态的确认。

依据 [国家卫星气象中心 FY-4 系列说明](https://sac347.nsmc.org.cn/nsmc/cn/satellite/FY4.html)，3 月上旬涉及星下点变化，因此优先用中下旬 105.0°E 数据。登记用 15 分钟名义时段，比较时按 AGRI 实际行时中点，在可用相邻扫描中匹配最近的 VIIRS 分钟中点，时差上限为 450 秒。用 [到件清单](results/module2/fhs_202403_inventory.json) 复核，四组各前三个候选的时间和窗口与下载前登记一致。20 份临时点表共 216,250,727 字节，两次盘点的来源、字节数、哈希及月记录数逐表相同。

### 2024 年 3 月同场结果

使用本地 `8a494de` 锁定的原生算法。高纬度、东南亚分别取白天和夜间首选窗口。另从下载前的候选表中，按实际云量选择 03-28 06:30 做多云补充。该补充与东南亚白天首选窗口位置相同，时间不同，单独列示。所有窗口按参考火点密集程度预选，不能外推为整月或全盘表现。

表中每项按 **同格命中 / 一格内一对一命中 / 背景告警** 排列。行内共用同一分母。FHS 使用 DQF=0 且类别为火点 10 或陆地 100 的像元，再与模块 1 的合格晴空内陆域取交集。背景为按 MODIS 与 VIIRS 目录排除邻近火点后的格次，仍可能存在未记录的火，不能把所有背景告警都算成误报。

| 时刻 UTC 与窗口 | 云量 | 参考格次 / 背景格次 | 上轮 | 校准物理基线 | 本轮候选 | 自适应热异常¹ | 官方 FHS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [03-26 05:30 高纬白天](results/module1/physics_comparison/fhs_202403/20240326053000.json) | 24.6% | 67 / 6,179 | 0 / 0 / 1 | 0 / 0 / 1 | 5 / 6 / 4 | 6 / 8 / 2 | 5 / 5 / 1 |
| [03-27 06:45 东南亚白天](results/module1/physics_comparison/fhs_202403/20240327064500.json) | 17.3% | 549 / 5,890 | 2 / 7 / 0 | 12 / 36 / 4 | 7 / 23 / 1 | 9 / 25 / 2 | 19 / 63 / 2 |
| [03-25 18:00 高纬夜间](results/module1/physics_comparison/fhs_202403/20240325180000.json) | 20.5% | 无共同支持 | — | — | — | — | — |
| [03-28 19:00 东南亚夜间](results/module1/physics_comparison/fhs_202403/20240328190000.json) | 14.6% | 495 / 12,128 | 21 / 26 / 1 | 16 / 19 / 1 | 4 / 5 / 0 | 32 / 39 / 7 | 0 / 0 / 0 |
| [03-28 06:30 东南亚多云补充](results/module1/physics_comparison/fhs_202403/20240328063000.json) | 52.8% | 258 / 2,743 | 2 / 3 / 0 | 8 / 18 / 0 | 3 / 7 / 1 | 5 / 10 / 2 | 5 / 26 / 3 |

¹ 自适应热异常为预先锁定的 `adaptive_thermal_1000` 对照，按开发校准集背景告警预算 0.1% 设阈。它与开发期被选作夜间候选的 `fusion` 不同。各列实际的背景告警数不同。观察到某列较好后再选用它，需要额外的独立验证。

- 两场首选白天合计，候选、物理基线同格均为 12/616，背景告警均为 5/12,069。一格内候选 29，物理基线 36。FHS 同格 24、一格内 68，背景告警 3。候选相对上轮的 2/616 确有增加，但未达到相对物理基线增加 10% 且一格内不下降的双重要求。
- 东南亚夜间候选命中 4/495，低于上轮和物理基线。FHS 在该有效域内没有火点判定。进入 FHS 交集前的 496 个可评 VIIRS 格次中，490 个同平台分钟聚合 FRP 低于 10 MW，且没有高置信度格次。仅凭这个窗口不能证明夜间普遍优于官方产品。多云补充窗口有 597 个目录格次，211 个落入云或可能云，262 个进入原生可评域，258 个进入共同评价域。这里评价的是多云区域中的可见部分。
- 高纬夜间首选窗内 FHS 只有 126、127、150、153、220 类，没有有效的 10 或 100 类。只用原生可评域，候选 0/14、物理基线 2/14，背景告警分别为 0、40，背景分母为 7,557。14 个参考格的匹配时差均大于 300 秒。03-26 17:45 备选窗同样缺少共同判定，03-31 22:45 备选火点的观测角超过 80° 限制。因此不能给出高纬夜间相对 FHS 的优劣。
- 五场都具备前十天同一名义时刻的 L1 和 CLM，实际每格可用天数还受质量和云况限制。03-26 05:30 缺前 30 分钟的扫描。03-25 18:00 前四帧的窗口内没有合格晴空像元。03-27 06:45 和 03-28 19:00 缺后一帧，匹配只在已有扫描间比较。五个窗口在原生可评域均无同时满足条件的高置信 MODIS 正例，MODIS 仍参与背景筛查。

**补充质量检查。** 从实际到件的夜间 L1 中，按北纬 50° 以上、S-NPP 夜间参考、行时和观测角预筛得到 91 个窗口时次。各用 128×128 格窗口的 96×96 格核心区，防止相邻窗口重复计数。只按 CLM 晴空和 FHS 可判定范围筛选，有 7 个窗口、11 个可能匹配格次。检查发现这 7 个窗口的 2 km C07 和 4 km C13 数字计数均整窗为零。虽然零落在文件声明的合法范围内，查表却会得到约 405 K 和 340 K，基础规则会把整片判为异常。将这些窗口标为不可用，不将其计入可评价正例或背景。保留局部饱和，并且不按单一避日标志排除整帧。新增检查用于跨订单回放及覆盖诊断的目标窗口，未改动已锁定模型、历史特征和阈值。

[质量检查和档案校验值](results/module1/physics_comparison/fhs_202403/support.json) 分开保存原生与共同可评域。已登记场景的共同计数见各场 JSON，`support.json` 中不再重复存储。[候选位置表](results/module1/physics_comparison/fhs_202403/candidates.csv) 有 66 条，按 UTC、行、列唯一，含 34 条云边候选。其中 65 条有可比 FHS 判定，1 条为空。上表统计评价域内的所有参考格次，不能用该候选表单独计算召回。

**下一步算法取舍。** 白天保持物理主干，把自适应局地热异常、太阳与观测角和历史温度联合用于高纬补检。夜间优先保留上轮评分作对照，用可用历史帧数和热异常约束补检。东南亚先区分云边、晴空内部和厚云不可判，再用图像模型复核弱信号。用独立地区和日期重新校准并锁定背景告警预算，另留完整日期作验收。超分辨率实验留到这个原生识别基线稳定后进行。

### 本轮运行入口

按 [README](README.md) 设置本机环境、归档和输出参数。复算时使用新产物路径，保留已有结果。

| 操作 | 入口及输入 |
| --- | --- |
| 参考格、切分及代理事件 | `module2.reference_events`，输入 `--archive --registration --modis-zip` 及原批、补样两组 `--samples MANIFEST DIR`，输出到 `--output DIR`。 |
| 原生图像对照训练 | `module1.image_baseline`，使用完全相同的两组 `--samples`、`--steps 300 --seeds 913 1913`。模型在 `results/module1/physics_comparison/data/image_weights/`，哈希在 [训练报告](results/module1/physics_comparison/image_models.json)。 |
| 空间独立登记 | `module2.regional_windows`，用 `--exclude` 排除两组既有样本清单，`--registration` 排除上一轮六窗。单独用 `--additional-to` 登记补充窗口。 |
| 区域开发样本 | `module2.regional_samples` 用 `--regions` 主登记表，只读取校准与开发复核的目标影像。派生特征在 `results/module2/data/regions/`。 |
| 选型和应用 | `module1.context_detector` 传入 README 中的模型和登记路径，`--samples` 指向区域开发特征目录，另给 `--registration`，不传输出目录时创建新锁。锁定后配 `--modis-zip`、`--registration` 和 `--output` 做区域验证。无标签推理单独使用 `--detect` 和 `--window`。 |
| 按传感器与区域复核 | `module2.modis_check` 先登记、后加 `--output` 评价。绘图与跨窗合并用 `module1.report_native RUN_DIRECTORY --regional`，只读已经锁定的逐窗输出。 |
| 真实业务产品对照 | `module2.fhs_inventory` 盘点，`module2.fhs_replay` 用预选时刻做共同域比较，`module2.fhs_support` 复核原生域、异常窗口和候选坐标。参数见 [README](README.md)。 |

以下为上一轮方案、结果及早期试验的原始记录。

**当前目标（2026-12-12）**　先交付能够从 FY‑4B 原生观测输出 2 km 活动火点的检测器，在未参与选型的样例上量化检出与背景告警。以后研究超分辨率时，保持 2 km 输出格、参考点、有效域、切分和评价程序相同，报告相同背景告警负担下的增量。本轮不引入超分输入，不以 FHS 到件为前提。第 1–52 节保留原设计和历史证据。

## 本轮执行计划（2026-12-12）

按用户最新要求，第一部分调整为用现有数据交付原生 2 km 昼夜候选、固定参数及独立评价。本次不等待 FHS。第 13 节保留原业务对照设想，不能据本轮结果声称优于 FHS。

| 步骤 | 工作与完成条件 |
| --- | --- |
| 1. 整理输入 | 对 2026 年 3 月 105.0°E 的 2 km、4 km L1 按实际扫描起止和版本配对，清点 CLM、FHS、导航、陆地掩膜和参考点表。分别报告文件存在、可打开、结构可用与实际回放支持。原件保留在各自原生目录，项目的 `results/module1/` 只存派生索引、参数与评价记录。 |
| 2. 补缺 | 核验 22 个开发时次和 6 个登记时次所需的 CLM。用已有 SHA-256 复核 VIIRS、完整 MODIS 月包和陆地底图。分清未提供、未下载、损坏和重复文件，不以近邻时次顶替。 |
| 3. 校准与开发复核 | 保留 03-01 至 03-25 开发边界。先跑现有测试，再以官方 CLM、共同陆地和实际行时重放第 13 节的开发窗。03-19 校准，03-22 至 03-25 开发复核。分别比较白天物理规则和夜间局部热峰在云边外扩 0、1、2 格下的表现。0.1% 为主背景告警预算，0.5% 为敏感性检查。 |
| 4. 迭代与锁定 | 在共同开发分母上比较物理、局部热峰、U-Net、时序 U-Net 和 Swin 混合模型。按下述规则分别选定昼夜参数。登记参数、质量筛选、代码和输入哈希，保留旧登记表原文。 |
| 5. 独立验证 | 锁定后只对 03-28、03-30 登记的四个主窗和两个夜间补窗计分。其余封存观测只允许按固定历史规则用作先前背景和相邻行时。按日期、昼夜、参考置信度分别列出共同有效域、同格及一格内命中和背景告警。夜间高置信支持不足时列为证据不足。 |

**选型口径。** 只在 03-01 至 03-16 的登记训练窗口学习权重。03-19 在相同背景上为每种评分单独拟合阈值。03-22 至 03-25 用于模型选择，属于开发数据。主工作点要求该分支开发复核的合并背景告警率不超过 0.1%，同时披露逐日偏移。依次优先同格命中更多、一格内一对一命中更多、背景告警更少、模型更简单。若均超预算则保留原半径 0 的校准阈值作探索性检查。0.5% 作为敏感性检查。保留旧阈值、纯 C07 空间评分作为对照。禁止按独立日重排阈值。按格次统计 VIIRS 标称或高置信植被火、高置信子集及 MODIS 补充结果，置信子集不可相加。没有可靠事件 ID 时不报告事件检出率。

**文献怎样转化为对照。** 下列 Zotero 条目按主库题录和摘要核对。开源论文提供实现细节，各文献数据源的性能不直接外推到 FY‑4B。

| 证据 | 对本项目的具体作用 |
| --- | --- |
| [Shirvani、Abdi 等，2023，P227GNEJ](https://doi.org/10.3390/rs15051342) | 参考 Sentinel-2 林火分割的残差与注意力设计，保留现有 U-Net 细尺度跳连和跨波段门控。 |
| [Hong 等，2024，A5TRAEGA](https://doi.org/10.1109/JSTARS.2023.3338448) 与 [Kang、Jang，2022，TEXBJE83](https://doi.org/10.1080/15481603.2022.2143872) | 静止卫星火点识别需要分开考察空间、光谱与历史信息。相同训练框架下比较原双尺度输入及追加 15、30、45、60 分钟历史热异常与有效标志。 |
| [Qiao 等，2023，G262BJHY](https://doi.org/10.1071/WF22220) 与 [Liu 等，2021，Swin 原论文](https://arxiv.org/abs/2103.14030) | FireFormer 用于监控相机。这里只借鉴移位窗口机制，在 U-Net 的融合瓶颈加入普通窗口及移位窗口，保持 2 km 输出分支。 |
| [Chen 等，2023，V9PAYSQZ](https://doi.org/10.1109/TGRS.2023.3274630) | FY-4B 监测对定位和背景条件敏感。保留行时匹配、同格和一格内结果，分开核查不同观测角的表现。 |
| [Xie 等，2018，B572KAHQ](https://doi.org/10.3390/rs10121992) 与 [Himawari-8/9 时空背景差异研究，2026](https://doi.org/10.3390/rs18060907) | 比较 C07 当前空间异常与历史局部对比度的变化。本机只有三月样本，短时变化使用此前 15–60 分钟有效值，长期基线沿用逐日因果窗口，不声称重现多年背景库。 |
| [Himawari-8/9 多尺度特征，2025](https://doi.org/10.1016/j.jag.2025.104416) 与 [GUARD-Net，2026](https://doi.org/10.1016/j.rse.2026.115702) | 将局部热异常、3×3 与 9×9 有效邻域均值纳入像元分类，并检查高温与边缘背景。在神经网络中沿用掩膜焦点损失、难背景采样和权重；未加入额外地形数据。 |
| [Xu 等，2017，JDSLDZJH](https://doi.org/10.1016/j.rse.2017.02.024) 与 [Xu 等，2021，M6CLGEVI](https://doi.org/10.1016/j.srs.2021.100016) | 静止卫星对弱火的检出受像元足迹与火强共同影响。分开报告低于 10、10 至不足 30、至少 30 MW，以及观测角 ≥45° 的结果。 |
| [Schroeder 等，2014，PXACG6JJ](https://doi.org/10.1016/j.rse.2013.12.008)、[Giglio 等，2016，QEKLJLV2](https://doi.org/10.1016/j.rse.2016.02.054) 及 [静止卫星与 Landsat 同步验证，2023](https://doi.org/10.1080/01431161.2023.2217983) | VIIRS 高置信度、标称及高置信度、MODIS 高置信度分别计数。按真实行时增加 ±300 秒子集检查。无目录记录的告警仅说明背景负担，不作为经独立验证的误报。 |

### 本轮方法对照与新样本来源

- 以官方 CLM 晴空格、质量码、水陆掩膜和真实扫描行时为共同条件。原设计以外的开发窗口由 `native_sampling.py` 在 03-06 至 03-16、03-19、03-22 至 03-25 中筛选。用 VIIRS 目录密度排序，核对太阳与观测天顶角、行时和 CLM。先预留开发复核与校准区，再选训练区。新增窗口与既有开发窗、独立登记窗和其他新增窗口均无空间重叠。目录富集样本适用于算法比较，不代表全盘火灾发生率。
- 保留白天物理规则、夜间局部热峰、两种云边外扩、单用空间异常、昼夜互换评分。新增时序对比评分、逻辑回归、随机森林、三种图像网络和融合评分。时序对比评分以当前空间温差除以 8 K，叠加半权重的近一小时局部温差变化，再除以 `0.25 + MAD / 4 K`。历史无有效值时只取当前对比。像元模型还接收共同 4 km 光谱差、时序证据与邻域特征。
- 三种网络使用相同起始主干参数、训练样本序列、标签和优化器。普通 U-Net 使用 13 个细通道和 6 个粗通道。时序模型在细支路追加 4 帧空间热异常和 4 帧有效标志。Swin 混合模型只在时序模型的融合瓶颈加入两个 8×8 窗口注意力块，第二个窗口移动 4 个特征格。各模型分别训练两个种子并平均输出的对数几率。融合评分使用逻辑回归和两种时序图像模型的有界分数，权重依次为 0.50、0.25、0.25，评分本身不是火灾概率。
- 为隔离补样作用，在同一套扩充后的校准和开发复核样本上重评原训练权重与扩充训练权重。没有用复核像元拟合阈值。独立验证前记录选定方法、源代码、参考清单、网络权重和阈值的哈希。独立评分后不再按验证集挑选方法。
- C07 信号检查对每个火点使用本格空间异常与 3×3 最大空间异常，分别同该帧背景的本格值和 3×3 最大值作秩比较。相等值计半，0.5 表示在该组的平均区分力接近随机。开发缓存的温差限幅为 ±96 K，独立窗口使用未限幅值。邻域结果只能提示空间错位或邻近热源的可能性，不能单独归因给分辨率。

### 进入独立验证前的开发决策

原训练集只有 51 个白天、82 个夜间参考格次。按目录补充 20 个窗口后，训练、校准和复核分别为 36、12、18 个窗口时次。训练集含 452 个白天、249 个夜间参考格次。训练、校准、复核各批次之间按日期隔离至少 48 小时。各网络均用种子 913 和 1913，每个种子在白天和夜间各更新 300 步。每步采 64×64 格图块，含火、难背景和普通背景的目标比例依次为 50%、30%、20%。

第二轮开发在首轮 12 种评分基础上增加 5 种当帧调整。局部热峰、逻辑回归和图像融合分数分别用同帧有效域的中位数和第 95 百分位归一化，组合权重为 0.50、0.25、0.25。邻域融合再将中心分数与 3×3 最大值按 0.75、0.25 加权。中心排序和局部排序分别取这两种组合分数的场景内秩，要求中心 C07 空间温差至少 1.5 K，邻格范围至少有 3 K 的热异常，且本格热峰高于同场第 95 百分位。排序只使用目标时刻的可观测像元。

部分评分跨日期后背景告警增加。为控制迁移偏差，在开发期增加 0.025% 和 0.05% 两档保守校准预算，连同原 0.1% 一起按上面的开发复核规则选型。三组阈值均只在 03-19 背景上估计。17 种评分和校准档位的比较属于探索性开发，不能据此作独立优越性判断。0.5% 保留作敏感性检查，不参与主方案选择。

| 分支 | 锁定方法 | 校准预算 | 严格大于阈值 | 开发复核同格 | 一格内一对一 | 背景告警 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 白天 | `local_rank` 局部排序 | 0.05% | 0.9990979433059692 | 14/907 | 30/907 | 83/132,024 |
| 夜间 | `nearby_consensus` 邻域融合 | 0.1% | 2.052665948867798 | 36/213 | 47/213 | 111/113,951 |

独立窗口按 03-28、03-30 的原始登记清单执行。03-28 部分空间范围与开发区重合，属于日期外验证。03-30 三个窗口均与本轮训练、校准及开发复核窗口空间分离。尚无跨事件身份清单，不宣称所有样本都是独立事件。所选方法在独立窗口的结果原样保留，无论是否超过背景告警预算。

**时序质量。** 若 CLM 的创建时间早于观测结束，目标帧仅作离线云筛选，并排除该帧作为其他时次的历史证据。缺 CLM 的扫描也不参与历史。保留实际行时 ±450 秒配对，不从异常的产品时间推断首报延迟。

如新的独立样例与已登记样例存在重叠，先检查事件和日期隔离。对未达标分支的后续修改，改用新的独立样本复核。

### 独立验证结果与适用边界

本地提交 `7fa1748` 在读取独立窗口观测值之前保存了 [锁定记录](results/module1/202603_native/native_lock.json)，SHA-256 为 `545ab4623479dc3cc4f06a4c10b8c4881c0d1ba9d6d261e22fc14310c71fd394`。六个结果文件均指向该记录。本轮没有按独立表现改选算法。总计 90,060 个有效格次，79,631 个天气背景格次，163 个候选，其中 22 个落在天气背景上。

| UTC 时次 | VIIRS 参考格次 | 旧阈值同格 | 锁定同格 | 锁定一格内 | 锁定告警总数 | 锁定背景告警 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 03-28 07:00 白天 | 258 | 67 | 6 | 8 | 9 | 0/8,689 |
| 03-30 03:15 白天 | 99 | 5 | 4 | 6 | 12 | 0/12,132 |
| 03-28 19:30 夜间 | 102 | 2 | 13 | 23 | 28 | 0/14,075 |
| 03-30 19:00 夜间 | 52 | 3 | 2 | 5 | 5 | 0/12,657 |
| 03-28 18:45 夜间补窗 | 1,434 | 36 | 44 | 71 | 84 | 3/10,231 |
| 03-30 18:00 夜间补窗 | 86 | 2 | 3 | 6 | 25 | 19/21,847 |

**白天的限制。** 旧阈值是原始登记配置，白天使用规则余量，夜间使用局部热峰。白天锁定排序阈值 0.999098 只允许极少量格次出报，两个候选密集的主窗共发布 21 次，即使全部同格命中也只有 21/357。实际同格命中 10/357，FRP 低于 10 MW 的 166 格次中没有同格命中。相同观测下旧阈值命中 72/357，背景告警 9/20,821；同一物理评分按 0.1% 重新校准后命中 60/357，背景告警 6/20,821。证明原生数据中还留有未被排序方案利用的信号。无法把这部分差距归因给分辨率，也不能据此声称超分能补回差距。

**夜间的取舍。** 锁定方案在夜间主窗同格 15/154，旧阈值为 5/154。增益集中在 03-28，03-30 从 3/52 降至 2/52。高置信子集共 6 格次，命中 4 个。夜间补窗中同格由 38 增至 47，背景告警也由 13 增至 22。预先保留的时序 U-Net 对照在补窗命中 106 个且背景告警 5 个，在夜间主窗则只有 10 个同格命中并产生 56 个背景告警。不同窗口的排序会发生变化。

**解释限制。** 主表按合格 VIIRS 标称或高置信植被火格次计数，同一时次同格只计一次。一格内使用一对一匹配，不同置信度及不同半径的计数不能相加。六窗均没有进入共同观测域的 MODIS 高置信参考，无法给出该传感器的独立检出率。两天夜间主窗在 ±300 秒子集的分母均为零，保留原 ±450 秒结果。该组是目录富集样本，只有两个独立日期，未估计全年、全盘误报率或显著性。背景告警为零也不代表无误报。后续模型更改须使用新独立样本检验，不能复用本次结果选阈。

**对照图与溯源。** [PNG 诊断图](results/module1/202603_native/native_comparison.png) 取 [扩充样本对照](results/module1/202603_native/expanded_comparison.json)、[当帧调整](results/module1/202603_native/scene_calibration.json)、[排序对照](results/module1/202603_native/rank_calibration.json) 和 [保守工作点](results/module1/202603_native/conservative_calibration.json) 的开发复核总计。图中显示格次总数及汇总分母上的比率，按每个网络两个种子的平均分数判定，未把种子当作独立样本。下表来自 [独立逐窗指标](results/module1/202603_native/independent/comparison.csv) 和 [两日合并计数](results/module1/202603_native/independent/pooled.csv)，比率按总数相除，不平均逐帧百分比。无假设检验或误差棒。[生成代码](src/module1/report_native.py) 验证结果与参数哈希后生成单份 600 dpi PNG。

### 复算与复核入口

沿用 [README](README.md) 中的本机环境、档案与输出变量。单帧识别不需要点表。训练与复核另需以下条件。各阶段用全新的产物位置复算，保留本次独立结果。

1. 用 `module1.input_inventory --archive ... --cloud-dir ... --output ...` 检查文件。前期开发窗口来自 `equal_alarm_holdout/weather_supervised_day_loss_ablations.json` 与 `weather_supervised_night_auxiliary_transfer.json`。用 `module1.native_sampling` 的 `--design` 传入两表，`--registration` 传入 `fhs_phase_holdout_preregistered.json` 以排除登记区，生成昼夜补样表。
2. 两批都用 `module1.supervised --clm-edge-design DAY NIGHT --sample-dir DIR`，传入 `--archive`、`--cloud-dir`、`--profile`、`--points`、`--modis-zip`、`--land-zip` 与 `--output`。原批张量在 `data/`，补样在 `data/additional/`。点表及候选配置哈希保存在登记表和两批回放记录里。
3. 用 `module1.native_models --samples MANIFEST DIR --seeds 913 1913 --steps 300 --weights WEIGHTS --output REPORT` 训练原批次。扩充训练将第二组 `--samples` 追加到第一组后，用 `--reference-fit REPORT WEIGHTS` 加载旧模型并在相同样本上对比。两轮权重分别位于 `data/initial_models` 和 `data/expanded_models`，训练用 CUDA。只加载本机可信的模型文件。
4. `module1.native_validation` 通过 `--calibration`、`--additional`、`--comparison`、`--weights` 指定两批清单与扩充模型。开发期用 `--sample-dirs` 加 `--context` 计算场景对照，再分别附加 `--conservative`、`--rank-report` 计算保守档和排序档。锁定时去掉 `--sample-dirs`，传入全部三份评分报告、原登记表和 `--lock`，同时核对原始输入和代码指纹。锁定后才使用 `--output` 计分，已存在的同锁定记录窗口会复用结果。
5. 结果检查用 `module1.report_native RUN_DIRECTORY`。本轮独立比较的所有源输入、网络和代码版本均按锁定记录绑定。重新训练后若哈希改变，应另行登记模型，不可冒用本次锁定记录。

## 1. 目标与模块接口

用 FY‑4B AGRI 原生 **2 km C07** 保留小火的像元级定位，用原生 **4 km C13** 提供长波光谱辅助证据。先建立可追溯到每条判据的 `Rule-2km`，再用同一套物理特征训练 `DualScale-FireNet`。`RF-2km` 用于对照逐像元标量学习与二维空间学习，FY‑4B L2 FHS 用于业务对照。

模块 1 的默认方案使用原生观测。模块 2 使用现有 MODIS 和 VIIRS 火点表提供匹配到 2 km 网格的参考正例、事件及切分清单。模块 3 的 1 km 插值和超分输入通过预留的尺度适配器接入，模块 4 在同一原生 2 km 输出网格上比较 `Native2km`、`Interp1km`、`SR1km`。后续三组共用 4 km 支路、主干、输出头、标签、损失、训练与评测协议。原生入口为 `stride=1`，1 km 入口经 `stride=2` 回到 2 km。

## 2. 处理流程

### 2.1 核验一组同场观测，建立公共索引

1. 配对同场 C07 与 C13 L1 文件，核验星下点经度、投影、网格原点、行列方向与有效范围。全圆盘标称尺寸分别为 **5496 × 5496** 和 **2748 × 2748**。网格尺寸和分辨率用于检查，子格归属以匹配版本的导航和足迹映射为准。 [国家卫星气象中心 AGRI 波段参数](https://www.nsmc.org.cn/nsmc/cn/theme/FY4B_instrument.html?type=3) · [FY‑4B L1 定位查找表说明](https://img.nsmc.org.cn/PORTAL/NSMC/DATASERVICE/AuxiliaryData/FY4B/FY-4B_L1_Lookup_Table_User_Manual-20240227.pdf)
2. 解码定标及质量信息，保留 C07 亮温和辐亮度、C13 亮温、缺测和饱和标志、云掩膜、土地覆盖、水陆掩膜、太阳天顶角（SZA）、观测天顶角（VZA）、太阳耀斑角和昼夜标识。保留云及云边外扩两种标志。背景筛选以 4 km 云掩膜外扩 1 格为起点，同时保留晴空云边格次的告警诊断标志。饱和子格及饱和候选中心的处理依据产品质量码和实样另定。
3. 分别保留逐行实际观测 UTC 和判定所用的可用性截点。前者用于极轨配对及历史时次匹配，后者用于因果回放和首报。整帧推理时须等所用行及波段齐备后出报。若采用逐行首报，同一扫描内的邻域和 4 km 证据也须检查可用时刻。逐行时间来源和出报口径需在试样阶段明确。
4. 产出观测索引，记录扫描标识、2 km 行列号、对应 4 km 足迹、观测时间、输入版本和有效性标志。用一组小窗先验证定标、子格归属和掩膜，再进入多日回放。

### 2.2 构建三类共享物理证据

| 证据 | 处理 | 输出 |
| --- | --- | --- |
| A · 2 km 空间异常 | 以 C07 为中心用 11 × 11 环窗去掉中心 3 × 3。以晴空、非饱和、云边外扩区之外、同主导地类的邻格求中位数及 MAD。有效同类格少于 16 时先扩大到 15 × 15，再放宽地类限制。 | 相对背景的亮温差 ΔT、MAD、有效格数及回退级别分别输出。 |
| B · 2 km 因果时序异常 | 以过去 10 天为起点，取历史同 UTC 时次 ±15 min 的晴空观测求稳健中位数，排除当时已告警的格次及异常高值。用同日更早的 3 h 至 30 min 窗口或相邻同类晴空背景格估计当日天气偏移，加到历史基线上。天气校正同样排除已有火情证据的格次。15/30 min 差分用当前亮温减去对应实际历史观测的亮温。 | 相对校正基线的亮温差、15/30 min 差分、有效历史天数及缺失标志。 |
| C · 4 km 光谱异常 | 按确认的空间响应，把同一 4 km 足迹内的 C07 子格（标称 2 × 2）在**辐亮度域**加权聚合，再转为 C07 亮温，与同足迹 C13 亮温求差。以 C13 原生网格计算该温差的空间和因果时序异常。 | C13 亮温、C07−C13 亮温差及其空间/时序异常、云掩膜和云边距离。 |

规则版按足迹索引把光谱判据关联到各个 2 km 子格。学习版先在 4 km 支路编码，再进行特征融合。两种方式的跨波段物理温差都在共同 **4 km 足迹**上计算。权重来源、部分子格缺失时的有效足迹条件、短时差分允许的时间偏差，均在素材核验后登记。证据不足时保留对应缺失标志。

**背景筛选。** 使用极轨火点表时，背景候选由 FY‑4B 自身的晴空、观测质量和地类条件确定。历史背景用决策时已知的告警与异常值筛选。背景可用性和监督标签分别记录，缺少极轨点匹配的晴空格次仍可参与稳健背景估计，其参考标签保持 `Unknown`。

### 2.3 对接模块 2，生成参考正例及数据切分

使用 `nodeda/11` 上的 MODIS 和 VIIRS 火点表。统一传感器、UTC 过境时间、经纬度、置信度及可用的 FRP。与 FY‑4B 逐行观测 UTC 按 **|Δt| ≤ 450 s** 配对。点表只有中心坐标时，以匹配的 FY‑4B 导航信息将点落到原生 2 km 格。检查时间精度，同一格次的重复参考点合并，保留来源和时差。极轨点用于离线验证，检测器使用决策时已可用的 FY‑4B 及背景资料。

| 标签 | 条件 |
| --- | --- |
| `1` · 参考火点 | 符合各自产品置信度与时间条件的 VIIRS 或 MODIS 火点，落入有效晴空 2 km 格。保留参考来源和 FRP 字段供分层。 |
| `−1` · `Unknown` | 未匹配到合格参考点的格次，以及云、水域、质量不合格、时间或置信度存疑的格次。保留已确认正例周围一圈缓冲标记，供后续负例筛选使用。 |
| `0` · 晴空无记录火背景 | 按天气条件筛选的有效晴空陆地，排除 450 s 内的 VIIRS、MODIS 目录火点及其一格缓冲。单独记录背景标签的来源证据。常规晴空、热裸地、晴空云边和已有证据标识的工业热源可按资料细分。 |

按 2026-12-04 确认的口径，天气筛选后的无目录记录区域可用于构建运行背景标签。该标签的误报率以晴空背景样本为分母，仍受参考火点表的过境覆盖和检测下限影响。原生判火扫描有独立覆盖证据时可另外报告该子集。置信度和 FRP 按实际点表来源解释。若采用 NASA VIIRS 375 m Collection 2 的最高置信类别，记录其与饱和火像元的关系、弱火样本量及筛选范围。 [NASA VIIRS 375 m Collection 2 产品说明](https://www.earthdata.nasa.gov/s3fs-public/2024-07/VIIRS_C2_AF-375m_User_Guide_1.0.pdf)

以独立事件 ID 和 UTC 日期块划分 `Train`、`Calibration`、`Sealed Test`，边界预留至少 60 min 隔离。先固定事件与日期归属，再生成训练 Patch。检查同一事件及重复格次是否跨组。长历史和同日回放可读取的更早观测随背景配置固定，检查标签隔离和时序因果性。

### 2.4 运行两条检测路径

- **`Rule-2km`** 按云、质量和白天强耀斑屏蔽候选。绝对高温通道联合 C07 绝对亮温与 4 km 光谱温差门槛。三证据通道要求空间异常超过 `max(a1, min(b1 × MAD, c_cap))`，且通过时序异常和 4 km 光谱检查。MAD 封顶以 6–8 K 为起点，光谱以宽松支持或否决式为起点。历史有效晴空少于 3 天时，测试收紧的空间＋光谱分支。输出带分支标志的火点判定与质量标志。
- **`DualScale-FireNet`** 细支路用 2 km 证据、几何、昼夜与地类，级宽起点为 32/64/128，保留完整 2 km 跳连。粗支路在 4 km 上接入光谱、云与云边距离，级宽起点为 24/48。在 4 km 和 8 km 对齐层门控融合，解码回原生 2 km 火点概率。模型规模起点为约 0.3–1.0 M 参数。
- **训练约定** 现有数据先支持 `Rule-2km` 回放和火点匹配。`DualScale-FireNet` 的原监督方案和 `RF-2km` 须具备可核验负例后再训练。届时只在 `Train` 配对采样 64 × 64 的 2 km Patch 和同足迹 32 × 32 的 4 km Patch。起始比例为含火 50%、难负例 30%、常规背景 20%。含火 Patch 中心可平移抖动。用 Masked Focal Loss 屏蔽 `Unknown`，对已确认的难负例施加附加权重。同步翻转或旋转两支路和标签，保留原定标亮温。`RF-2km` 复用同一套已确认标签及标量特征。

### 2.5 校准、比较、冻结

以下为完整评估设计。第一阶段验收采用第 13 节的昼夜同场对照。

1. **开发与调参。** `Train` 按日期/事件交叉验证，先确定规则版的背景窗、MAD 封顶、光谱否决及时序缺失回退。默认单帧达到阈值即发报。若试验对低分候选做连续两帧确认，以实际确认时刻计首报，并报告延迟。
2. **点表条件下的工作点。** 在 `Calibration` 全图推理。参考火点检出率以共同有效域内成功配对的参考正例格次为分母。告警密度以同一时空范围内的 FY‑4B 有效观测格次为分母。按昼夜与 VZA 分层报告两项指标及计数，据此记录规则阈值。取得独立核验负例后，可按设计以 `FP / (FP + TN)` 校准 **0.1%**、**0.5%** 像元误报率工作点。
3. **做消融与业务对照。** 在共同配对清单和有效域上比较 `仅空间 → ＋因果时序 → ＋4 km 光谱`，以及 `Rule-2km` 和同期 FY‑4B L2 FHS。FHS 保留其产品工作点。监督模型达到数据条件后，再加入 `RF-2km`、`DualScale-FireNet` 及分别加入 C08、C14 的对照。 [FY‑4B FHS 产品与编码说明](https://img.nsmc.org.cn/PORTAL/NSMC/DATASERVICE/OperatingGuide/FY4B/%E9%A3%8E%E4%BA%91%E5%9B%9B%E5%8F%B7B%E6%98%9F%E4%BA%A7%E5%93%81%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E%E6%96%87%E6%A1%A3_%E7%81%AB%E7%82%B9%E7%83%AD%E7%82%B9%E6%A3%80%E6%B5%8B.pdf#page=4)
4. **冻结后盲测。** 用 `Calibration` 汇总按 FRP 分层的参考点检出率（有可用 FRP 时含 <10 MW 与 10–30 MW 弱火组）、告警密度、样本量和共同观测覆盖。冻结代码、数据切分、特征配置、规则阈值和已有模型与校准参数后，在 `Sealed Test` 全域推理一次。按预先固定的口径报告指标及相对于极轨过境时刻的告警时间差。独立核验负例可用时，可一并报告四类背景误报率。

## 3. 实现与验收顺序

| 阶段 | 进入下一步前的检查 |
| --- | --- |
| 合成样例与小窗联调 | 常量辐亮度聚合保持常量，非均匀子格用辐亮度加权得到预期结果。2 km 与 4 km 对齐，切块覆盖边缘，缺测和饱和可追踪。 |
| 背景与规则回放 | 同类邻格不足及历史天数不足可触发对应回退。追加晚于判定截点的帧，既有背景、告警和首报保持一致。核查云边、热裸地、固定工业热源及持续火污染背景的例子。 |
| 火点对接与模型检查 | 核查点坐标落格、450 s 边界、重复点合并和正例缓冲。事件及日期分块在采样前固定。进入监督训练时验证 `Unknown` 的零损失和 2 km/4 km Patch 足迹配对。 |
| 冻结与对照 | 用共同支持域核查参考火点检出率和告警密度的分母。独立负例可用时另核查误报率工作点。记录 FRP 分层、业务覆盖、代码和输入版本。 |

## 4. 数据位置与执行时核对项

| 用途 | 已知位置及待核对内容 |
| --- | --- |
| FY‑4B 观测 | 本机档案根目录为 `G:\01_FY卫星档案\FY4B\AGRI`。已核对 `01_L1原始观测/FDI/2000M`、`01_L1原始观测/FDI/4000M` 和 `01_L1原始观测/GEO/4000M` 目录。首轮选取同场 C07/C13 样例，检查定标、质量码、扫描时刻和共同覆盖。 |
| 定位与背景资料 | 档案的 `03_定位查找表与压缩原件` 中有 105.0°E、133.0°E 各自的 2 km/4 km 查找表目录。按观测文件的星下点选用。执行时核验云、地类、水陆掩膜、空间响应权重，以及候选时次前约 10–15 天和当日前序实测观测。 |
| MODIS/VIIRS 参考火点 | 火点表位于 `nodeda/11`。对接时核对具体节点、目录、时段、数据版本，以及观测时间精度、经纬度、置信度和 FRP 字段。点表用于构建参考正例。 |
| 业务对照与附加波段 | 档案已见 FHS 产品手册。业务对照需核验同期 FHS 观测文件；开展波段消融时核验同场 4 km C08/C14。 |

## 5. 项目目录与 Git

工作流文档位于项目根目录。以下路径随相应工作开始使用。

| 路径 | 用途 |
| --- | --- |
| `src/module1/` | 正式处理和识别代码。 |
| `tests/module1/` | 可复用的测试代码和可进入 Git 的小型人工构造样例。 |
| `tmp/module1/` | 本地调试脚本、临时测试输入输出和日志，沿用现有 Git 忽略规则。 |
| `results/module1/` | 正式的小型诊断结果、评测和版本清单。 |
| 外部数据路径 | AGRI 档案、MODIS/VIIRS 火点表、批量特征、模型权重及其他大体量输入输出。 |

文档、代码、可复用测试与小型配置按实际变更跟踪。实验清单记录 Git 提交、输入产品版本或标识、数据切分版本、运行参数及产物位置。

## 6. 本机回放、数据状态与复算

- 正式入口为 `src/module1/rule.py`。在项目 `src` 下用已配置科学依赖的解释器执行 `-m module1.rule --help`。主要参数为档案根目录、UTC 起止时刻、2 km 行列窗口、已有火点表和输出目录。默认取过去 10 天同时次历史观测，使用 C07 的 2×2 辐亮度均值与官方 C07 4 km 样值核对聚合。如需诊断空间门槛，可显式传入 `--day-space`、`--night-space` 和 `--mad-cap`。
- `--cloud-dir` 接收与 L1 配对的官方 L2 CLM NetCDF。流程把 CLM 晴空类别与 DQF 有效标志共同用于筛选，所用 L1、CLM 产品的最晚创建时刻进入可用性检查。本轮诊断显式开启 `--diagnostic`，用 C13 亮温筛去冷云，并报告尚缺地类掩膜的状态。官方 CLM 文件须用实样复核。 [NSMC CLM 产品说明](https://img.nsmc.org.cn/PORTAL/NSMC/DATASERVICE/OperatingGuide/FY4B/FY-4B_Product_Instruction_AGRI_CLM.pdf)
- 通过 PKU 的 Tailscale 中转已实测登录 `nodeda` 和 `node11`。首轮使用已在本机归档的 S‑NPP、NOAA‑20、NOAA‑21 三份 NASA FIRMS VIIRS Collection 2 火点表，避免等待远端定位。仅用火点表中的高置信植被火点，并限制在当前开发日期和窗口。MODIS 的三月全球月包及按窗口提取结果见第 7 节。
- 已从卫星中心目录逐时次核实 2026-03-20 04:00–05:45 UTC 共 8 个与 L1 同场的 CLM 文件，合计 33,500,976 字节。归档元数据可查，下载环节需要实名账户会话。 [NSMC FY‑4B CLM 数据目录](https://data.nsmc.org.cn/DataPortal/cn/data/dataset.html?dataTypeCode=CLM&instrumentTypeCode=AGRI&satelliteCode=FY4B) · [NSMC 下载帮助](https://data.nsmc.org.cn/DataPortal/cn/support/faq.html)

| 开发期试算 | 有效 2 km 格次 | Rule-2km 告警格次 | VIIRS 同格检出 | 一圈邻域诊断 |
| --- | ---: | ---: | ---: | ---: |
| 2026-03-20 04:00–06:00 UTC，白天 8 帧 | 353,104 | 468 | 8/30 | 16/30 |
| 2026-03-15 17:00–18:00 UTC，夜间 3 帧中 1 帧有效 | 44,944 | 7 | 0/5 | 1/5 |

两组都使用 FY‑4B 2 km 行列窗口 `1744 2624 240 240` 和 ±450 s 配对。夜间 17:15、17:30 的原始 C07/C13 在该窗口为填充值。白天空间证据产生 1,395 个候选，叠加因果时序后为 468 个，参考火点同格检出均为 8 个。白天 22 个同格漏检的空间异常中位数约 1.94 K。首轮参考点距 FY‑4B 行观测时刻约 303–413 s，同格与邻域结果均受时间和足迹配对影响。结果见 [白天回放](results/module1/20260320_0400-0600_day/summary.json) 和 [夜间回放](results/module1/20260315_1700-1800_night/summary.json)。

本机 RTX 3060 Ti 已通过 `DualScaleFireNet` 的 GPU 前向、反向和一次优化器更新。模型 815,681 个参数。规则、配准、因果性、云质量码和网络测试放在 `tests/module1/`。已用一组真实白天观测核验去掉未来扫描后结果一致，并用真实夜间缺测帧核验缺测隔离。临时测试输入及输出在测试通过后清理。真实数据训练和误报率验收仍需满足第 2.3 节与第 2.5 节的数据条件。

## 7. 候选算法比较

在同一次原生 2 km 回放上比较原规则余量、空间异常、空间与因果时序加权、短时升温增强四个分数。粗尺度温差仍在 4 km 共同足迹计算，作为评分的独立输入。基础原规则的连续余量在零阈值处须复现原规则。

首轮开发日期为 2026-03-14、03-16，留出日期为 03-22、03-24。西部窗口 `1544 2320 240 240` 回放 06:00–08:00 UTC，东部窗口 `1744 2624 240 240` 回放 18:00–19:15 UTC。两套窗口各自比较候选方法，统一使用 VIIRS 标称及高置信植被火点。留出日期与开发日期之间保留超过 48 小时间隔，既有封存日期继续封存。该阶段按日期隔离，独立火事件归并留待模块 2 完成。

每个窗口在开发集按 **1,300 告警格次／百万有效观测格次** 确定阈值，随后原样应用到留出日期。报告留出告警量、同格检出、FRP 分层和 ≤300 s 时差子集。点表阶段的告警密度用于比较筛查负担。具有独立无火标签后再计算 FPR 并检查业务工作点。

### 首轮留出检验

| 候选 | 白天 VIIRS 检出／告警 | 夜间 VIIRS 检出／告警 | 白天 MODIS 检出／告警 |
| --- | ---: | ---: | ---: |
| 原规则余量 | 549/5,574 · 4,241 | 5/215 · 1,190 | 60/187 · 831 |
| 空间异常 | 594/5,574 · 4,646 | 2/215 · 921 | 67/187 · 970 |
| 空间与时序加权 | 519/5,574 · 3,906 | 5/215 · 2,829 | 58/187 · 823 |
| 短时升温增强 | 465/5,574 · 3,441 | 6/215 · 6,722 | 54/187 · 647 |

白天留出告警密度升至约 4,803–6,485／百万，开发期的固定阈值未保持原定告警负担。暂保留原规则为对照。下一轮增加局部热峰形状，并以逐帧相同上限比较候选排序。在三个 3 月 21 日晴空陆地诊断窗口中，560 个符合 FY‑4B 质量条件的候选对照格均未报警。这些格子尚未纳入正式无火样本，且三个窗口的覆盖范围有限。

三月全球 MODIS C6.1 订单 `860236` 当时已完整下载，ZIP 有 229,066 行观测记录。对两个原生 2 km 窗口提取 3 月 14、15、16、20、22、24 日的原始观测字段和 FY‑4B 行列号，得到 1,630 行。MODIS 对照使用 03-22 08:00–08:30 UTC 和 03-24 07:30–08:00 UTC 的西部窗口，阈值继承自 VIIRS 开发期。两组对照均使用 450 s 配对，只计各自的参照火点。原下载路径 `C:/Users/msi-beijing-home/Downloads/DL_FIRE_M-C61_860236.zip` 在 2026-12-12 复查时已失效。 [试算区域点表](results/module1/equal_alarm_holdout/modis_c61_pilot_roi_202603.csv) · [验证结果目录](results/module1/equal_alarm_holdout/)

已查到同场官方 FHS 2 km 产品样例。正式对照仍需取得配套 FHS、CLM 和可用于误报评估的无火支持域。已登录的 CMA CLM 检索页停在验证码。

### 局部热峰与相同逐帧告警量

以 03-14、03-16 的西部窗口 06:45–07:30 UTC 为开发时段，03-23、03-25 的同时段为新留出。局部热峰方案加入中心像元与一圈邻格的空间异常对比。逐帧负担比较仅按当前帧分数排序，为各候选保留约 1,300 个告警／百万有效格次。

| 候选 | 固定开发阈值检出／告警 | 相同逐帧告警量检出／告警 |
| --- | ---: | ---: |
| 原规则余量 | 505/4,746 · 2,657 | 93/4,746 · 348 |
| 空间异常 | 557/4,746 · 2,925 | 94/4,746 · 347 |
| 空间与时序加权 | 526/4,746 · 2,607 | 94/4,746 · 348 |
| 短时升温增强 | 476/4,746 · 2,276 | 91/4,746 · 348 |
| 局部热峰 | 576/4,746 · 2,985 | 94/4,746 · 348 |

固定阈值下，局部热峰的检出增益伴随更多告警。在逐帧告警量对齐后，原规则、空间异常、时序加权和局部热峰的检出数相差最多 1 个。当前保留原规则为基线，尚未冻结业务算法。 [局部热峰留出结果](results/module1/equal_alarm_holdout/compact_peak_day.json)

## 8. 真实观测上的正例—未标注学习

通过 `src/module1/learn.py` 训练逐像元模型与双路 U‑Net。两者使用同一套 13 个原生 2 km 特征和 6 个原生 4 km 特征。VIIRS 植被火点提供正例。FY‑4B 的全部有效格次用于估计未标注总体的风险项，包含已匹配火点；任何未匹配格次均未写成无火标签。正例先验 0.02 是本轮试验设定。极轨火点的抽样偏差和先验的不确定性均会限制分数的解释。 [非负正例—未标注风险估计](https://proceedings.neurips.cc/paper_files/paper/2017/hash/7cce53cf90577442771720a370c3c723-Abstract.html)

训练使用西部窗口 03-13 和 03-14 的 06:15–07:00、03-16 的 06:45–07:30。阈值校准使用西部窗口 03-19 的 06:30–07:15。独立检验使用东部窗口 03-22 和 03-24 的 06:15–07:15。时刻均为 UTC。训练配置为固定种子 913，各 160 步，在校准集按每百万有效格次 1,300 个告警设定阈值。留出集比较固定阈值和逐帧同告警量两种口径。附报允许一格偏移的命中数，以及按 UTC 日归并的空间连通诊断簇。诊断簇只用于减少密集点的影响，正式事件 ID 仍由模块 2 提供。

### 跨窗口实测

| 候选 | 固定校准阈值检出／告警 | 同等逐帧上限检出／告警 | 同等逐帧上限诊断簇命中 |
| --- | ---: | ---: | ---: |
| 原规则余量 | 51/1,578 · 269 | 64/1,578 · 457 | 39/314 |
| 空间异常 | 43/1,578 · 224 | 60/1,578 · 457 | 36/314 |
| 局部热峰 | 51/1,578 · 253 | 67/1,578 · 457 | 39/314 |
| 正例—未标注逐像元模型 | 19/1,578 · 2,569 | 7/1,578 · 457 | 6/314 |
| 正例—未标注双路 U‑Net | 0/1,578 · 1,833 | 0/1,578 · 443 | 0/314 |

训练、校准、留出分别有 9、3、8 帧，共 553、902、1,578 个参考正例格次。双路 U‑Net 在西部校准集的同格检出也是 0/902。当前损失、先验与样本条件下，两种学习模型都没有取得规则对照的排序性能。局部热峰在东部只多检出 3 个格次，诊断簇命中与原规则相同，<10 MW 子组为 12/1,070 与 13/1,070。继续保留原规则和局部热峰作为后续对照。 [跨窗口训练及留出结果](results/module1/equal_alarm_holdout/pu_geographic_holdout.json)

对前序的 3 月 20 日白天和 3 月 15 日夜间小样，另用一对一邻格匹配重算。同格／一格分别为 8/30 与 15/30，0/5 与 1/5。原白天不限匹配的 16/30 中有一个告警被两个正例共用。两组样例均无时差 ≤300 s 的配对。邻格结果用于区分定位偏差和同格信号不足。

同一套 4 km 网格上，用上述各一个有参考点的实测时次核对辅助波段。C08−C13 与 4 km C07−C13 的像元相关分别为 0.998 和 0.978，C08−C07 绝对差的第 95 百分位分别为 0.82 K 和 0.38 K。这是共变诊断。C08 是否改善弱火检出，以及 C14 对云边误警的影响，仍需独立消融。

## 9. 局部升温和辅助波段消融

本轮从 `compact_peak` 出发，单独检验局部升温、C08 背景异常和 C14 分裂窗，并比较局部升温与 C14 的组合。局部升温是 2 km C07 两时次亮温差减去其 11×11 环窗背景，以 15 分钟为主，30 分钟为回退。中心格两时次均须通过有效性筛选，背景邻格还需通过两时次背景筛选。C08−C13 与 C13−C14 的背景异常在原生 4 km 网格计算，按父格索引用于评分。C14 分量减去局部偏高的分裂窗差带来的惩罚，作为试验性云边约束。反演仍使用 C13 冷云代理，C14 消融没有引入官方云产品。 [FY‑4B AGRI 分裂窗用例](https://doi.org/10.1029/2024JD042526)

白天开发为 03-08、03-09，留出为 03-12、03-18，每日 06:00–07:15 UTC，使用西部窗口。夜间开发为 03-08、03-09，留出为 03-19、03-21，每日 18:00–19:15 UTC，使用东部窗口。采用同一有效域、同一组 VIIRS 参照点和每百万有效格次 1,300 个告警的比较上限。同时报告同格命中、一对一邻格命中、FRP <10 MW 和时差 ≤300 s 的子组。

### 留出检验与固定热源压力测试

| 候选 | 白天 VIIRS 同格／一格 | 夜间 VIIRS 同格／一格 | 白天 MODIS 同格／一格 |
| --- | ---: | ---: | ---: |
| 原规则余量 | 45/789 · 63/789 | 1/316 · 13/316 | 11/189 · 34/189 |
| 局部热峰 | 48/789 · 67/789 | 1/316 · 15/316 | 10/189 · 38/189 |
| 局部升温 | 41/789 · 63/789 | 2/316 · 13/316 | 8/189 · 36/189 |
| C08 背景异常 | 46/789 · 66/789 | 1/316 · 14/316 | 10/189 · 39/189 |
| C14 分裂窗 | 48/789 · 67/789 | 1/316 · 15/316 | 11/189 · 39/189 |
| 局部升温＋C14 | 40/789 · 63/789 | 2/316 · 13/316 | 8/189 · 37/189 |

表内使用统一逐帧上限。白天 VIIRS 与 MODIS 各候选的实际告警量分别为 391 和 108。夜间存在阈值并列，表内候选实际告警为 515–522。固定开发阈值下，局部升温在白天 VIIRS 上检出 25/789、99 次告警，局部热峰为 21/789、101 次告警。该差异未在统一逐帧上限复现。夜间即使采用一对一邻格匹配，最高也只命中 15/316。目前保留原规则与局部热峰作为主要比较对象，C14 暂列待验证选项。 [白天 VIIRS](results/module1/equal_alarm_holdout/physical_ablations_day.json) · [夜间 VIIRS](results/module1/equal_alarm_holdout/physical_ablations_night.json) · [独立 MODIS](results/module1/equal_alarm_holdout/physical_ablations_modis.json)

固定热源压力测试使用西部独立窗口 `1120 640 160 160` 和 3 月 12、18、19、21 日各一帧。以 MODIS C6.1 推断类型 2、置信度至少 30、逐行时差至多 450 s 配对去重，76 个匹配格次中 35 个通过 FY‑4B 诊断筛选。约 50 个告警的负担下，原规则命中固定热源 1/35，同格；按一对一邻格为 4/35。局部热峰与 C14 均为 3/35 和 8/35。这个样本专门挑战非植被热源，尚无全域误报分母。缓存的 947 个条带候选晴空格也尚未通过足迹边界准入。 [固定源试验](results/module1/equal_alarm_holdout/physical_ablations_static_sources.json) · [MODIS 类别说明](https://firms.modaps.eosdis.nasa.gov/descriptions/FIRMS_MODIS_Firehotspots.html)

同场业务 FHS 已获下载授权。3 月 22 日 06:00–06:14 UTC 和 3 月 24 日 18:00–18:14 UTC 两组检索页已填好，CMA 要求验证码。独立卫星中心入口也要求重新登录和验证码。本轮未收到样例文件。 [CMA 数据检索](https://data.cma.cn/data-service/category/8/807/search/SK.1367.001)

## 10. 持续热源的历史降权

在原规则余量和局部热峰中各加入一条可开关的降权分支。对每个原生 2 km 格，用此前十天同日内时段（±15 min）、同昼夜、已观测且通过质量筛选的 C07 计算对当地邻域的热异常。只有至少 5 天有效、至少 3 天且占至少一半有效日达到热异常要求、首次与最近一次相隔至少 4 天的格次才有资格降权。昼间和夜间热异常门槛分别为 4 K 和 3 K。若当前空间异常较历史热点中位数增强 4 K，或当前去背景的短时升温达到 4 K，降权归零。其余符合条件的格次最多扣除 5 K。这是排序调整，同一位置仍可被选为告警。算法计算历史分数时只使用 FY‑4B，MODIS 固定源类别仅用于外部评价。

使用 `compare.py --persistence` 回放。植被对照使用与前轮同口径的 VIIRS 标称或高置信分类。固定热源对照使用 `--reference-type 2`。所有比较同时报出从开发集确定的锁定阈值和约 1,300 告警／百万有效格次的逐帧排序结果。

### 留出评价与未触发原因

约 1,300 告警／百万有效格次下，加入降权前后，白天原规则均检出 26/1,230，局部热峰均检出 30/1,230。夜间均检出 2/154。四帧独立固定陆地热源挑战中，34 个格次通过 FY‑4B 诊断筛选。原规则在 41 次告警中同格命中 0 个固定热源，一对一邻格命中 3 个，加入历史降权后相同。局部热峰的同格和邻格命中分别仍是 1 和 5。 [白天植被](results/module1/equal_alarm_holdout/recurrence_vegetation_day.json) · [夜间植被](results/module1/equal_alarm_holdout/recurrence_vegetation_night.json) · [固定热源](results/module1/equal_alarm_holdout/recurrence_static.json)

对 3 月 17 日和 21 日的三个例子复核了 45 个通过筛选的固定源格次。33 个在具备最低历史覆盖后仍未达到三次热异常，10 个历史覆盖不足，1 个因当前升温解除降权，仅 1 个实际降权。由此暂保留原规则，不启用这项降权。 [触发诊断](results/module1/equal_alarm_holdout/recurrence_activation.json)

另用 3 月 13 日之前有至少 5 个独立日期的 MODIS 类型 2 记录冻结固定源位置，得到 37 个先验格。该先验覆盖上述 45 个格次中的 29 个。对先验格同样使用不超过 5 K 的降权，并对当前异常强化或短时升温保留豁免。按相同逐帧告警量重放后，原规则和局部热峰命中固定源的数量均未变。两个植被火测试窗口内均没有先验格，本轮因此没有检验固定源旁边新起的植被火。 [历史位置先验试验](results/module1/equal_alarm_holdout/stationary_catalog_probe.json)

## 11. 弱火辐亮度注入与真实火点迁移

`src/module1/inject.py` 在实际 FY‑4B 背景上，向原生 2 km C07 添加四档定标辐亮度增量 0.025、0.075、0.2、0.6。以总和为 1 的示意 3×3 响应核分配增量，随后按该帧 C07 定标系数量化到原码值，再用本机定标表转为亮温。饱和或落在无效定标范围的注入位置被剔除。光谱量先在 4 km 足迹上聚合，再重新计算。注入只修改当前帧的 C07，C13 及历史观测保持固定。四档在一帧实测背景中对应中心亮温增幅中位数约 0.49、1.54、3.98、10.77 K。该响应核是试验设置，档位不等同于真实 FRP。 [NOAA 地球静止轨道火点辐射定标方法](https://www.ospo.noaa.gov/resources/documents/ATBD/ATBD_GOES-R_FIRE_v2.7_Oct2020.pdf)

配对 U‑Net 学习注入位置相对同一背景的分数增量，并约束远离注入处的评分变化。训练没有把未匹配像元标为无火。检验包括未见背景的注入激活计数，以及原规则、局部热峰、学习评分、局部热峰结合学习评分在真实 VIIRS 火点上的对照。

训练窗口为 `1744 2624 192 192`，用 03-13 04:15–04:45 与 03-16 04:30–05:00 UTC。阈值由同窗口 03-19 05:00–05:30 UTC 的真实未标注观测校准，告警预算为 1,300／百万有效格次。真实留出使用北部窗口 `1488 2688 192 192`，时刻为 03-24、03-25 的 05:45–07:00 UTC。该轮迁移以白天为主，夜间验收仍待做。

### 注入结果与真实数据对照

北部留出窗口的四档中心亮温增幅中位数为 0.52、1.67、4.24、11.33 K，各有 200 个配对注入。约 4.24 K 档在锁定的校准工作点上，原规则新增触发 9 个，配对 U‑Net 新增触发 179 个。约 1.67 K 档两者分别为 0 和 12，约 0.52 K 档均为 0。真实留出只有 82 个可配对格次，其中 79 个低于 10 MW。逐帧接近相同告警量时，原规则同格检出 1 个，局部热峰、配对 U‑Net 和融合都检出 2 个。合成增益未在这个真实弱火样本上稳定复现。 [配对训练和真实留出结果](results/module1/equal_alarm_holdout/radiance_injection_transfer.json)

印度中央白天背景的约 4.05 K 档中，原规则新触发 6/20。苏门答腊夜间背景约 2.82 K 档为 11/20，约 0.91 K 档为 0/20。苏门答腊白天样例没有可用注入位置，追查发现当时的 20° 耀斑筛选排除了窗口内全部像元，原始观测本身有效。 [不同背景的注入试验](results/module1/equal_alarm_holdout/radiance_injection_sensitivity_scopes.json)

## 12. 按陆海条件核验耀斑筛选

苏门答腊窗口为 `2560 2540 180 180`。03-23 的 06:00 和 06:15 UTC，窗口内 C07、C13 与逐行时间均有有效记录，耀斑角范围分别为 6.65–15.10° 和 10.40–18.52°。针对 3 月 23、24 日 06:00–07:00 UTC，比较原 20° 筛选、关闭筛选诊断、只对保守内陆格放宽筛选。内陆掩膜来自获批下载的 Natural Earth 1:10m 陆地多边形 5.1.1，按原生导航落格后，向内蚀刻两格。海岸和其他格次保留原筛选。统一报告通过筛选的观测、可配对火点、同格告警以及原共同支持域上的变化。云筛选仍为 C13 温度代理。 [Natural Earth 陆地边界](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-land/)

### 内陆例外与相同总告警数

八帧内，原 20° 筛选保留 42,927 个观测格次与 26 个参考火点，其中同格检出 6 个、共 123 个告警。内陆例外保留 117,866 个观测格次与 94 个参考火点，固定原阈值同格检出 7 个、共 252 个告警。新增覆盖的 68 个参考格次检出 2 个，原共同支持域少检出 1 个。回顾性将内陆方案约束到同样 123 个告警后，检出 4 个。暂以 `--inland-land-zip` 实验开关保留，原生窗口 CLI 已实算复现。 [覆盖复核](results/module1/equal_alarm_holdout/glint_inland_evaluation.json) · [相同总告警数](results/module1/equal_alarm_holdout/glint_inland_matched_alarms.json)

## 13. 冻结判定与未达标处理

1. **第一阶段验收。** 白天和夜间各自与同场 FY‑4B L2 FHS 比较，两者均需达标。高置信 VIIRS 植被火点为主参考，MODIS 补充。同格命中和一格内一对一命中同时报告，有事件清单时按事件去重。使用相同晴空观测范围、时间配对、火点参考和背景格。候选检出更多且背景告警不增加，或检出持平且背景告警减少，判定该分支优于 FHS。用来自不同 UTC 日期的独立样例核实结果。
2. **候选及复核。** 先比较白天物理规则与夜间局部热峰。候选阈值在独立于验收样例的校准数据上锁定。同场等背景告警预算用作工作点诊断，便于判断性能差异来自阈值还是评分。只针对未超过 FHS 的分支继续尝试，并用独立样例复核。
3. **交付。** 保留达到目标的昼夜算法及参数，随同 FHS 产品版本、样例清单、检出和背景告警计数交付。完整封存期的全盘回放、各项消融和扩展分层留作后续评估。

### 无同场 FHS 时的阶段 1 调整建议

**拟调整的目标。** 建立可复算的 FY‑4B AGRI 原生 2 km 昼夜火点识别算法。用官方 CLM、真实扫描行时、独立 VIIRS 参照和同一晴空背景，在未用于调参的日期上分别验证白天和夜间的检出、告警负担及适用范围，确定可试运行的算法和固定参数。MODIS 用于补充核对。取得同场 FHS 后，再单独开展业务性能对照。

**候选。** 白天以物理规则、夜间以局部热峰起步。以 C07 空间异常作为同输入、同评价域的基础对照，保留已有原规则用于夜间诊断。开发留出在接近相同总告警量时，白天候选与 C07 空间对照同格命中 188 和 168 个，夜间为 15 和 14 个。两组使用 C13 云代理，数值仅用于确定优先复核的候选。 [开发留出结果](results/module1/equal_alarm_holdout/weather_rule_physical_evidence_ablations.json)

**最小验证。** 先用开发期 CLM 回放并选择云边外扩与昼夜阈值。以校准期晴空无目录火点背景的 0.1% 为首选试算工作点，0.5% 检查放宽后的取舍，另报告锁定阈值在独立日的实际告警率。验收前固定共同有效域、匹配规则和阈值。在已登记场景中分别给出同格和一格内一对一命中，按 UTC 日期报告重复性。有独立事件 ID 时补报事件检出。VIIRS 高置信单列，夜间标称置信按实际数量另报，避免把不同置信度混成同一个分母。同平台同过境火点聚合至 FY 网格后报告 FRP 分层，并单列行时差不超过 300 秒和观测角分组。检出分母从同步、可评价的参照形成，云边筛选造成的漏检计入同一分母。 [独立场景及置信度支持](results/module1/equal_alarm_holdout/fhs_phase_holdout_preregistered.json)

**判定。** 昼夜各用至少两个有合格火点参照的独立 UTC 日期检查重复性。以冻结阈值的实际检出和背景告警判断可试运行性，在相同背景告警负担下优先比较一格内一对一命中，并检查同格及较强火点的变化。采用复杂候选需有可复核的收益，单日或少量参照上的微小变化不足以支持升级。若简单方案已经达到预先约定的告警负担且检出可重复，可将其作为对应分支交付。晴空且目录无火记录的格次用于报告背景告警，只有原生极轨覆盖和无火质量码均核实的子样本用于估算误报。夜间已登记场景在官方云筛选前仅有 6 个高置信格次，单列其结果，证据不足时按预定行时和几何条件先补独立夜间样例。两路均通过后，可交付独立验证的试运行算法，FHS 相对性能在同场产品到件后单独报告。

### 先用官方 CLM 优化候选

固定白天物理规则和夜间局部热峰的评分，先用目标时次官方 CLM 将陆地观测划分为晴空有效域与被排除区域。在晴空有效域内按真实行时匹配 VIIRS 参照，并用同期 VIIRS、MODIS 记录排除有火格及其邻域，形成共同背景。比较云边 0、1、2 个原生 4 km CLM 格的告警抑制。各方案共用评价分母，云边被抑制的真火仍计为漏检。用原锁定阈值检查净变化，并在独立校准场景上以 0.1% 和 0.5% 背景告警率另定阈，再转移到开发留出场景。

`module1.supervised --clm-edge-design PHASE_RECEIPT ... --cloud-dir DIR` 可先跑到件的一路，目标时次要求有官方 CLM。程序在回放辐射前逐份检查目标文件能否打开，并在文件截断时报告文件名和时次。已有较早 CLM 用于因果历史；较早扫描缺掩膜时，试算使用 C13 云代理并记录来源。优先调参和复核既有样例所需的 22 份目标 CLM，时次均为 UTC，时间段按原生 15 分钟步长取首尾两帧和中间帧。

| 用途 | 白天 | 夜间 |
| --- | --- | --- |
| 校准 | 03-19 06:30–07:00 | 03-19 18:00–19:00 |
| 开发留出 | 03-22、03-24 各 06:15–07:00 | 03-23 14:30、03-24 15:00、03-25 19:00–19:45 |

确认云边筛选是否减少背景告警且保住检出后，分别锁定昼夜阈值与筛选参数。03-28、03-30 已登记窗用于有 FHS 的独立比较。FHS 到件前可完成 CLM 约束下的候选选择与阈值校准。 [独立场景清单](results/module1/equal_alarm_holdout/fhs_phase_holdout_preregistered.json)

原设计各项试验的实测证据和扩展评估缺口如下。开发期的天气背景计数表示晴空且同期火点表无记录的格次。

| 设计项 | 已完成的验证 | 尚需的对照 |
| --- | --- | --- |
| 1 空间环窗，2 地类约束 | 7／11／15 格环窗在实测窗口比较。局地 WorldCover 接入及配准通过联调。 | 在同一有标签支持域比较不限地类、主导地类、主导地类加高程。 |
| 3 历史长度，4 天气校正 | 已完整回放 7／10／15 天历史与关闭校正。逐像元、同类邻区和关闭校正已在伊朗同一地类窗口实测。 | 用同期官方 CLM 与较广的地类、天气样本复查。 |
| 5 短时证据，6 云边扩张，7 辅助波段 | 已比较单帧、15／30 分钟、短时累积与网络四帧因果残差。CLM 与一格云边扩张通过输入联调。C08、C14 已分别与主方案比较。第 51 节量化夜间事件首报变化。 | 用同期官方 CLM 比较 0／1／2 格膨胀。扩展到更多昼夜事件复核首报。 |
| 8 C13 门槛，9 MAD 上限 | 共享云筛选和历史证据下，已比较三种光谱判别和 MAD 无上限、4／6／7／8 K，并核对条件控制迁移。 | 用官方 CLM、业务 FHS 和完整因果告警反馈复核候选。 |
| 10 昼夜与观测角，11 历史回退 | 已在同一批天气背景中比较全局、分昼夜、分昼夜与观测角的锁阈迁移。历史不足的 3／5 天和 1.5／3 K 四组已回放。 | 用同期官方云掩膜和核验背景复测分组工作点，再执行冻结盲测。 |
| 12–13 网络结构，14–15 标注与切片，16–17 损失与昼夜权重 | 深宽、融合、损失和昼夜独立／共享已有配对 GPU 对照。邻格标注和切片对照见第 46 节。 | 选定学习方案后，需核对其在官方云支持域及独立日期的转移表现。 |
| 18 工作点，19 连续性复核 | 已报告开发期天气背景的 0.1%／0.5%／1.0% 工作点，完成短时确认和累积评分对照。低分两帧确认已做昼夜留出对照及独立夜间事件首报回放。 | 正式共同背景上的昼夜、VZA 工作点校准，学习概率校准验证，以及不同场景的事件首报复核。 |

## 14. 连续弱热信号候选

通过 `compare.py --sequence` 比较两帧确认和短时累积。以当前格至少有 2 K 空间异常为前提，前 15 分钟只在一格范围内找弱热证据，按逐行实际时间和产品创建时刻检查因果性。两帧确认使用前后两次证据的较小值。短时累积允许加入再早 15 分钟的补充，但中间缺测时不会跨过缺口。两条候选均保留原规则当帧分数。每段先读 30 分钟预热，预热观测不计入比较分母。

印度中央 `1600 1500 180 180` 使用 03-13、03-16 的 07:00–07:45 UTC 开发，03-22 08:00–08:45 与 03-23 07:00–07:45 UTC 留出。另读 03-22 09:45 和 03-24 09:15 UTC，用 MODIS 阳性独立检查。苏门答腊 `2560 2540 180 180` 使用 03-12、03-16 开发，03-24、03-25 留出，时刻为 18:00–19:00 UTC。独立西部窗口用 MODIS 固定陆地热源作压力测试。

统一报告同格检出、一对一邻格检出、配对时差至多 300 s 与低于 10 MW 的子组。空间诊断组按每块连续时段内的一格膨胀连通计算，正式火事件仍由模块 2 编号。助推告警同时报告所需前一观测的产品年龄，不能由此估计距真实起火的绝对延迟。当前仍用 C13 冷云代理。

### 连续判别结果与分辨率口径

相近告警量下，印度白天 VIIRS 同格命中：原规则 34/1,255，两帧确认 33/1,255，短时累积 34/1,255。MODIS 同格原规则 16/320，短时累积 18/320，命中空间诊断组为 11 和 10。苏门答腊夜间原规则 4/130，局部热峰 14/130，两帧确认 9/130，短时累积 10/130，全为低于 10 MW 的参考格次。固定源压力测试中，两条连续分支的邻格命中均为 4/45，原规则为 3/45。连续方案暂未成为默认。 [印度白天](results/module1/equal_alarm_holdout/sequence_india_day.json) · [MODIS 对照](results/module1/equal_alarm_holdout/sequence_india_modis.json) · [苏门答腊夜间](results/module1/equal_alarm_holdout/sequence_sumatra_night.json) · [固定热源](results/module1/equal_alarm_holdout/sequence_static_sources.json)

VIIRS/MODIS 的观测尺度比 FY‑4B 细。当前统计先把参照点按时间匹配和原生 2 km 格聚合为格次，印度白天的 1,255 是配对格次，包含同一火场的多格或多时次。相同告警负担下，原规则在低于 10 MW 的 1,135 个格次中检出 18 个，在至少 10 MW 的 120 个中检出 16 个。全体匹配结果继续如实报告，用于量化性能随 FRP、VZA、昼夜和配对时差的变化。正式判定在查看封存结果前确定可比子组与验收标准，以同场 FHS 的检出及误报工作点、公平配对与独立火事件表现为依据。全量极轨火点的百分之百复现没有作为完成要求。当前点表阶段的 FRP 来自被选入该格次的单条极轨参考，尚未做多卫星 FRP 求和。

## 15. 昼夜分支候选

以太阳天顶角 90° 为界，白天使用原规则余量，夜间使用局部热峰。两者共享质量、耀斑、空间与时序背景，以及原生 4 km 光谱证据。正式入口 `rule.py --diurnal-cutoffs DAY NIGHT` 可输出 `diurnal_peak_candidates.csv`，其中每个点标明使用的分支。印度白天 03-22 08:15 UTC 与苏门答腊夜间 03-24 18:15 UTC 的真实命令行实测分别输出 27 和 14 个点，作为接口复核。

白天阈值 −1.350006 来自第 14 节印度白天开发集的原规则；夜间阈值 0.655433 来自苏门答腊夜间开发集的局部热峰。测试区域及日期为：白天窗口 `1440 1980 180 180`，03-24 07:00–08:00 与 03-25 06:00–07:00 UTC；夜间缅甸北部 `1480 2040 180 180`，03-23 19:00–20:00 UTC；夜间印度中部 `1480 1320 180 180`，03-25 19:00–20:00 UTC。用 VIIRS 参考、约每百万有效格次 650、1,300 和 2,600 个告警的三个统一逐帧上限，以及跨地区继承的锁定阈值分别比较。另以此前已知的两个夜间 MODIS 固定源场景做压力复核。

### 候选选择及适用证据

| 参照窗口 | 原规则同格／告警 | 昼夜组合同格／告警 | 共同参照格次 |
| --- | ---: | ---: | ---: |
| 白天新窗口 | 15／239 | 15／239 | 116 |
| 印度中部夜间 | 13／116 | 18／116 | 110 |
| 缅甸北部夜间 | 5／119 | 5／120 | 43 |
| MODIS 固定源夜间压力组 | 0／32 | 1／32 | 22 |

统一负担为约每百万有效格次 1,300 个告警。白天组合按设计等同原规则，13 个 ≥30 MW 参照格次中命中 7 个。印度中部夜间，组合新增的 5 个命中来自 <10 MW 组，两个 ≥10 MW 格次在两种方法下均命中。两个新夜间窗口合计，在 650、1,300、2,600 三档负担上，原规则命中 14、18、19，组合命中 14、23、29。两者在固定源压力组的一对一邻格命中均为 5，夜间局部热峰增加 1 个同格固定源命中。独立 Aqua 小样中，缅甸北部两者均同格命中 3/4，印度中部样例无合格配对。 [白天迁移](results/module1/equal_alarm_holdout/diurnal_day_transfer.json) · [印度夜间](results/module1/equal_alarm_holdout/diurnal_night_india.json) · [缅甸夜间](results/module1/equal_alarm_holdout/diurnal_night_myanmar.json) · [固定源压力](results/module1/equal_alarm_holdout/diurnal_night_static.json)

暂选 **白天原规则＋夜间局部热峰** 进入 FHS 对照，保留原规则作基线。跨区固定阈值下原规则与组合的夜间命中为 15／153 和 19／153，告警数为 158 和 175。白天固定工作点迁移至新窗口产生 710 个告警，明显高于目标告警负担下的 239 个。现有阈值属于工程候选，仍需同场 FHS 与核验无火格校准。通过 `rule.py --diurnal-profile` 读取 [候选配置](results/module1/equal_alarm_holdout/diurnal_candidate_profile.json) 可复算。配置记录开发来源及校验值，运行结果记录配置文件 SHA-256。

独立 Aqua 小样中，缅甸北部在 30 个告警下两者都是 3/4 同格、4/4 一对一邻格。印度中部 Aqua 的这一个时次无合格配对。该对照样本不足以确认 VIIRS 上观察到的夜间增益。 [Aqua 缅甸](results/module1/equal_alarm_holdout/diurnal_modis_myanmar.json) · [Aqua 印度](results/module1/equal_alarm_holdout/diurnal_modis_india.json)

候选配置示例（在项目的 `src` 目录下，使用具备项目依赖的 Python）：

```text
-m module1.rule --archive <AGRI档案> --output <新输出目录> --window 1480 1320 180 180 --start 2026-03-25T19:00Z --end 2026-03-25T20:00Z --diurnal-profile ../results/module1/equal_alarm_holdout/diurnal_candidate_profile.json --diagnostic
```

候选配置的原生夜间命令行复算已通过。印度中部 03-25 19:00–20:00 UTC 的四帧，输出 154 个候选告警并同格命中 15/110，与锁定阈值的独立迁移结果一致。该运行仍用 C13 冷云代理，正式 FHS 对照与可核验无火 FPR 保持待验。

## 16. 晴空控制格次实测

`module1.negative_support` 复用 03-21 的 VIIRS 条带质量、MVCM 云分类和原生光学足迹模拟，在十个校准窗口重新运行 FY‑4B 原规则、校准规则和已锁定的昼夜候选。该试验只读校准日期，保留相同 FY‑4B 支持域与阈值。以下各层重叠，不能合计。

| 条带证据 | 候选格次 | 通过 FY‑4B 筛选 | 默认规则告警 | 校准规则告警 | 昼夜候选告警 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 名义覆盖、陆地和可信晴空中心 | 947 | 877 | 0 | 1 | 1 |
| 其中两格范围内有云中心 | 425 | 407 | 0 | 1 | 1 |
| 四窗口光学模拟全覆盖并具可信晴空中心 | 589 | 589 | 0 | 1 | 1 |
| 其中单扫描足迹模拟全覆盖 | 540 | 540 | 0 | 1 | 1 |

校准规则和昼夜候选告警在同一窗口，即 03-21 06:45 UTC 的白天云邻近场景。589 个条件格次里有 93 个夜间格次，两个方法都未触发。单个足迹内缩 1 m 检查通过的格次为零，且当前没有独立量化的光学足迹边界误差界。严格准入的无火格次仍为零，表内只报告诊断告警。官方 FHS 样例尚未取得，中心说明的下载路径需要实名账户提交订单。 [实测明细](results/module1/equal_alarm_holdout/conditional_negative_support_march21.json) · [国家卫星气象中心数据服务说明](https://satellite.nsmc.org.cn/DataPortal/cn/support/faq.html)

## 17. 同一 FY‑4B 格内的参考火强

在保留原有逐行时间配对及阳性格次清单的基础上，以原选中的点确定卫星和观测分钟。对落在同一 FY‑4B 2 km 格、分配到同一个 FY‑4B 时次、来自同一卫星同一分钟的有效正 FRP 记录去重后求和。经纬度相同的重复记录计一次。没有可用正 FRP 记录时保留在强度未知组。VIIRS C2 375 m 火点表中的 FRP 来自 750 m M13 反演，已按同一 M13 像元中的火点分配。以点中心落格得到的和是火强诊断量，完整足迹、分钟边界和点表质量筛选仍会影响它。 [NASA VIIRS C2 用户指南](https://earthdata.nasa.gov/s3fs-public/2024-07/VIIRS_C2_AF-375m_User_Guide_1.0.pdf#page=8)

全样本保留 `同格命中`、`同帧一对一邻格命中` 和 `≤300 s 配对`；同时按 `<10`、`10–<30`、`≥30 MW` 和未知强度报告。业务验收继续比较独立火事件并按昼夜、实际观测角度和云条件分层。FRP 用于诊断能力边界，各分组阈值仅作统计分档。正式结论取决于同场 FHS 对照与独立无火样本的实测误报工作点。

印度 03-22、03-23 白天用第 14 节相同观测和逐帧预算回放。原规则发出 176 次告警，1,255 个参照格次中同格命中 34 个，一对一邻格命中 47 个；时差 ≤300 s 的 306 个格次内同格命中 19 个。格内合计 FRP 后，原规则在三个强度组的同格命中分别为 11/928、13/274、10/53。单条参考时的对应计数为 18/1,135、12/114、4/6。原规则在相近告警量下命中 ≥30 MW 格次 10/53，短时累积命中 12/53，两者全样本同格均为 34。当前结果来自同一批回放窗口，强火组仍需更多独立事件和短时差样本复核。 [印度白天格内火强回放](results/module1/equal_alarm_holdout/scale_comparable_india_day.json)

## 18. 强火格次的规则限制因素

在 `module1.compare` 加 `--diagnose-strong`，以格内合计 ≥30 MW 作为本次排查范围。逐格报告 FY‑4B 行时差、观测天顶角、C07 空间与历史温差、4 km 光谱温差、两个规则分支各项余量及逐帧告警阈值。识别分数由绝对亮温分支和背景分支中余量较高者决定，限制项指该分支余量最小的证据。同帧邻近告警仅用于定位诊断，该字段允许多个参考格看到同一个告警。候选比较仍使用一对一邻格统计。框内参考格的强火分档与筛选判据沿用第 17 节。

原两窗口的 53 个强火参考格次集中在两帧。03-22 08:15 UTC 的 39 个格次同格命中 3 个，FY‑4B 晚于极轨 310–330 秒。03-23 07:00 UTC 的 14 个格次命中 7 个，FY‑4B 早于极轨 32–111 秒。两帧 VZA 分别约 34.0–37.1° 和 33.6–37.0°。日期、火场和配对时差在这两帧中一起变化，无法分离时差效应。43 个同格未命中中，限制项为 C07 空间异常的有 30 个，为 C07 历史异常的有 13 个。6 个未命中的格次附近有告警，属于定位诊断计数。这个样本支持优先核验空间背景尺度。 [原窗口逐格诊断](results/module1/equal_alarm_holdout/strong_fire_diagnosis_india_day.json)

在相同逐帧阈值下，对逐格余量做单项移除计算。分别放开 C07 空间、C07 历史或两项 4 km 光谱要求后，43 个未命中格次中分别有 6、7、0 个同时满足其余判据。配对时差 ≤300 s 的未命中格次内，对应为 0、1、0 个。许多格次同时受空间与历史背景限制。这个计算针对强火参考格的判据余量，实际候选比较还需在全部有效观测上统计告警负担。

## 19. 核对评估窗口边界上的行时配对

03-22 的 08:43:30 和 08:44:30 UTC 极轨记录，最近的实际行时在 08:45 UTC 名义扫描。上一帧扫过对应区域时尚早，超出 450 s 配对要求。将该帧纳入评估时，参考、有效观测格次和告警一起计入。回放现在先在评估帧和与时间容差重叠的相邻扫描之间找同一原生格真实行时最近的帧，再按最近帧归属评估窗口。相邻扫描只读用于关联的 L1 行时，本帧的检测分数由当时可用的数据计算。

读取极轨点表的时间预筛使用待回放图块的实际行时中点范围，再扩展 ±450 s。澳大利亚南半球图块验证了这一修正。03-24 名义 14:15 UTC 帧在目标图块的行时为 14:24:35–14:25:11 UTC。同一批点以原单帧名义时间预筛时得到零个配对，以真实行时预筛时得到 36 个匹配格次，其中 31 个处于排除背景计算边界后的内部域。新口径同时适用于单帧 FHS 对照。

重放确认新增 249 个有效参考格次，合计 1,504 个；≤300 s 的参考格次由 306 增至 353。原规则在共同逐帧告警预算下发出 205 次告警，同格命中 39 个、一对一邻格命中 66 个，≥30 MW 组命中 11/59，≤300 s 组命中 20/353。短时累积在 206 次告警时同格命中 41 个，≥30 MW 组命中 14/59，≤300 s 组同样命中 20/353。沿用各自在开发集锁定的阈值时，原规则和短时累积分别为 234 与 332 次告警，需要同场误报校准来比较固定工作点。本轮维持昼夜主候选，将短时累积保留作独立窗口对照。

扩窗后原规则 48 个强火未同格命中的格次中，33 个受 C07 空间温差限制，15 个受 C07 历史温差限制。固定逐帧阈值逐项放开时，空间、历史和两项 4 km 光谱判据分别可补回 7、8、0 个强火格次。在时差 ≤300 s 的强火组，该数量为 0、1、0 个。近时差强火仍只来自 03-23 的一帧。 [同场扩窗回放与逐格证据](results/module1/equal_alarm_holdout/line_clock_complete_india_day.json)

对保存的 59 个 ≥30 MW 参照格次补做空间连通诊断。将行列最大距离不超过两格且名义扫描相差至多 15 分钟的参照连接，以连通组为分母。共 49 组，其中 8 组至少有一个格同格告警，13 组至少有一个格的一格邻域出现告警。03-22 与 03-23 的同格组命中分别为 3/38 与 5/11。将连通距离改为一格或三格，同格组命中均为 8 组，分母分别为 52 和 48。强火检出差异在降低密集格次权重后仍能看到。连通组用于诊断，正式火事件由模块 2 登记。 [逐格诊断输入](results/module1/equal_alarm_holdout/line_clock_complete_india_day.json)

## 20. C07 空间背景环窗消融

`module1.compare --spatial-ablations` 对照 7×7、11×11、15×15 的 C07 主环窗。每种方案扣除中心 3×3，主环窗至少需要 16 个有效背景格，必要时使用共享的 15×15 后备环窗。保留同一观测筛选、参考配对、历史和光谱证据。改变的是 C07 空间背景中位数、MAD 及夜间局部热峰中的空间对比。夜间阈值在苏门答腊 03-12 和 03-16 的 18:00–19:00 UTC 开发，固定后分别用于苏门答腊、缅甸和印度；白天则使用印度 03-13 和 03-16 的开发阈值。

| 区域时段 | 共同参考格次 | 7×7 同格命中 | 11×11 同格命中 | 15×15 同格命中 |
| --- | ---: | ---: | ---: | ---: |
| 印度白天 | 1,504 | 39 | 39 | 37 |
| 孟加拉湾北部周边白天 VIIRS | 116 | 14 | 15 | 15 |
| 印度白天独立 MODIS | 320 | 13 | 16 | 15 |
| 苏门答腊夜间 | 130 | 14 | 14 | 11 |
| 缅甸夜间 | 43 | 5 | 5 | 5 |
| 印度夜间 | 110 | 18 | 18 | 18 |

表内告警预算均约为 1,300／百万有效格次。印度白天的 7×7 与 11×11 分别告警 206 和 205 次，一对一邻格命中分别为 70 和 66，≥30 MW 同格命中 12 和 11，≤300 s 同格均为 20。三处夜间在 650、1,300、2,600 三档预算合计，7×7 与 11×11 的同格命中均为 26、37、43。1,300 档的邻格命中分别为 51 和 50，告警均为 476 次。锁定阈值时 7×7 相比 11×11 在夜间印度多命中 1 个且少告警 19 次，在苏门答腊多命中 1 个且多告警 38 次。本轮对照没有按 VZA 分层估计性能。 [印度白天](results/module1/equal_alarm_holdout/spatial_rings_india_day.json) · [三个夜间区域](results/module1/equal_alarm_holdout/spatial_rings_night_transfer.json)

白天区域迁移沿用 03-24 07:00–08:00 UTC 与 03-25 06:00–07:00 UTC 的孟加拉湾北部周边窗口（21.2–25.0°N、89.2–93.4°E）。独立 MODIS 使用 03-22 09:45、03-24 09:15 UTC 的印度窗口。MODIS 小样三个主环窗均发出 58 次告警，11×11 同格命中最多。依据当前几组转移结果，昼夜主候选采用 11×11 原生格主环窗。 [区域迁移及 MODIS 对照](results/module1/equal_alarm_holdout/spatial_rings_day_transfer.json)

## 21. 同场官方 FHS 对照入口

`module1.fhs` 读取已下载的 FY‑4B 2 km 全圆盘 NetCDF，按星下点、名义起止时刻和原生格网核验同场 L1。保守评估域取候选有效像元与 FHS 的火点或陆地类别（10、100）、`DQF=0` 好像元的交集。以同场高置信 FIRMS 植被火参考格次计算两者的同格及一对一邻格命中，并报告总告警、共同支持域与告警重合。候选同时在冻结工作点和逐帧对齐的 FHS 告警负担下报告。FHS 是业务基线，非告警格保持无火状态未知。正式回放提供同期 CLM 与地类栅格，`--diagnostic` 使用 C13 云代理的试算口径。 [FY‑4B FHS 格式说明 V1.0.2 第 9 页](G:/01_FY卫星档案/FY4B/AGRI/04_产品手册/FY-4B_AGRI_L2_FHS_NOM_2000M_V1.0.2.pdf)

端到端测试将一份临时编码样例与 03-22 08:15 UTC 的真实 FY‑4B L1 和 VIIRS 点表配对，核验了网格、共同支持域和告警匹配。样例与临时输出已清理。业务对照结果仍待第一批真实 FHS 文件验证。

档案内已核对 03-22 06:00 UTC 与 03-24 18:00 UTC 的 2 km 和 4 km L1 配对均齐全。这两个候选时次仍缺对应 FHS NetCDF。

已在中国气象数据网完成两份文件的检索和下单。订单生成后由网站后台处理，页面显示等待期间尚无可下载文件。全圆盘参考检查使用真实行时及相邻扫描归属。03-22 06:00 UTC 在 FY‑4B 云及地表筛选前有 4 个高置信 VIIRS 格次，分布在澳大利亚西南部；标称及高置信 MODIS 有 53 个格次，其中澳大利亚东南部试验窗口含 39 个。03-24 18:00 UTC 在同样口径下两个点表均无可配对植被火格次。该夜间文件适合检查同场告警数及重合，阳性检出率需另选有同期参考的夜间时次。

## 22. VZA 分层与阈值迁移

`module1.compare --view-strata` 从每个 FY‑4B 有效原生格以及对应 VIIRS 正例的实际观测天顶角分组，分界为 45°。先按整个共同有效帧定告警预算，再分组报告告警数、观测格次、同格检出、≤300 s 子组和格内 FRP ≥30 MW 子组。另按昼夜分别在日期隔离的开发场景比较合并阈值与分角度阈值，两套阈值使用约每百万有效格次 1,300 告警的同一开发目标。分角度阈值为工作负担校准，用于评估跨区域稳定性。

低角白天为印度，较大角白天为中国东北（中心试验窗口 `600 3420 150 150`）。夜间低角开发用苏门答腊，检验用印度；较大角开发用澳大利亚东部（`3870 4446 180 180`），检验用中国东北及华北（`560 3420 150 150`、`700 3060 150 150`）。首轮东北 03-17 16:15、17:30 UTC 的 L1 观测为两种分辨率配对，两个窗口各有 5,625 个有效 C13 原生格，最高亮温分别为 268.55 K 和 268.96 K。C13 270 K 温度代理筛选后有效格数为零，所以第二轮用具有有效支持的澳大利亚观测确定较大角阈值。气候、地表、火活动与地理区域在样本中随观测角共同变化。

| 白天 11×11 主候选工作点 | VZA <45° 同格／告警 | VZA ≥45° 同格／告警 |
| --- | ---: | ---: |
| 现有配置阈值 | 38／234 | 400／1,294 |
| 两档合并校准 | 7／25 | 153／462 |
| 按 VZA 分档校准 | 38／234 | 69／190 |
| 相同逐帧告警预算 | 39／205 | 43／114 |

两个白天验证分档的参考格次为 1,504 和 4,216，有效观测格次分别为 161,084 和 89,304。VZA 分档开发阈值分别为 −1.350006、7.410019，相比现有配置降低了东北验证窗口的告警负担，同时损失一部分命中。较大角分档的 7×7、11×11 和 15×15 在相同逐帧预算下均命中 43 个。在真实 CLI 的独立小窗中核对了各角度分项与总格次、告警、正例和命中数相加一致。 [白天数据与阈值对照](results/module1/equal_alarm_holdout/view_angle_day_202603.json)

夜间中国东北及华北的较大角组有 114 个参考格次。现有阈值发出 29 个告警、同格命中 6 个。将澳大利亚东部开发得到的较大角阈值 −0.117861 迁移过去，告警上升至 46 个，仍命中 6 个。相同逐帧预算下该组为 20 个告警、同格命中 5 个。印度低角同口径为 116 个告警、命中 18/110。单一较大角阈值的夜间迁移缺少稳定收益。 [夜间跨区数据](results/module1/equal_alarm_holdout/view_angle_night_202603.json)

澳大利亚东部另用 03-11 15:00、03-20 15:30 UTC 开发，以 03-24 14:15、03-25 14:45 和 15:15 UTC 检验。真实行时修正后共有 76 个通过筛选的参考格次，时差均 ≤300 s，格内 FRP 均低于 30 MW。验证域 VZA 约 50.9–64.2°。现有夜间阈值、澳大利亚当地阈值与相同逐帧预算分别产生 130、30、174 个告警，同格命中均为零。7×7 和 15×15 环窗在相同逐帧预算下也未同格命中。本轮白天可控制工作负担的分角阈值保留作候选，夜间使用原有主候选。 [澳大利亚夜间独立验证](results/module1/equal_alarm_holdout/view_angle_night_australia_202603.json)

按第 19 节修正预筛后，逐条核对了本节白天与跨区夜间验证集的参考记录，身份及归属均相同。夜间苏门答腊开发窗的记录有新增，同步复算开发诊断；阈值按全部有效格次的无标签告警排序确定。

## 23. 夜间弱火的辐亮度评分

`module1.compare --radiance-evidence` 比较三种基于 C07 的备选。单格评分以原生 C07 定标辐亮度减去局部背景。通过定标表把背景亮温和 MAD 映射到辐亮度域，归一化尺度以 1 K 及两个定标码值的辐亮度增量为下限。背景历史和 4 km 光谱证据有界加权。邻域版额外使用同昼夜、有效邻格的 3×3 热异常，因果版再用已到达且实际行时在前的前一帧。邻域、前一帧都以中心格具有本帧正辐亮度超量为前提。由原规则绝对分支确认的高温格有单独的评分保留。3×3 权重为固定试验设置。 [NOAA 静止卫星火点算法理论说明](https://www.star.nesdis.noaa.gov/goesr/documents/ATBDs/Enterprise/ATBD_Enterprise_Fire_Hot_Spot_v2.7_2020-10-31.pdf#page=24)

| 夜间留出组 | 参考格次 | 现有局部热峰 | 单格辐亮度 | 加邻域 | 加因果支持 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 澳大利亚，原三帧 | 76 | 0 | 0 | 0 | 0 |
| 澳大利亚，新增两帧 | 83 | 0 | 2 | 0 | 0 |
| 印度 | 110 | 18 | 18 | 16 | 17 |
| 缅甸 | 43 | 5 | 5 | 4 | 4 |
| 苏门答腊，两帧 | 14 | 2 | 2 | 2 | 2 |

表内为约 1,300 告警／百万有效格次时的同格命中。澳大利亚五帧的逐帧告警均为 290，单格辐亮度一对一邻格命中 5，现有局部热峰为 0。单格辐亮度的开发阈值迁移到印度、缅甸、苏门答腊时分别发出 293、143、123 次告警，局部热峰按同一开发策略为 108、8、12 次。固定陆地热源小样均为 32 次告警，原候选与单格辐亮度各同格命中 1/22，一对一邻格为 5 和 4。 [真实火点留出](results/module1/equal_alarm_holdout/radiance_evidence_night_202603.json) · [固定热源对照](results/module1/equal_alarm_holdout/radiance_evidence_static_source_night.json)

澳大利亚原留出 03-25 14:45、15:15 UTC 的 45 个参考格，原规则 4 km 温差和光谱支持门全部通过，同格 C07 空间异常为 0.23 和 0.25 K（各帧中位数），两格内最大为 2.21 和 2.95 K。原规则和局部热峰的两格匹配在这两帧均为零。在独立背景注入实验中，澳大利亚约 1.11 K 档的 18 个注入点，原候选新增告警 0、单格辐亮度新增 3。印度约 3.24 K 档四种方法均无新增告警。注入亮温档位及空间核用于比较灵敏度，真实火点表现见表。 [成对辐亮度注入](results/module1/equal_alarm_holdout/radiance_evidence_injection_night.json)

为检验固定阈值跨区使用，另比较两种夜间排序。对全帧有效分数减去第 95 百分位数，再以第 99 与第 95 百分位数之差作尺度，尺度下限为 0.5。单格自适应版用该尾部归一化分数；融合版平均辐亮度与现有局部热峰各自的归一化分数。两个版本独立在实际开发窗按告警预算锁定阈值。

单格自适应保留了单格辐亮度在相同告警量下的各区同格和邻格结果。采用独立开发锁定的阈值 1.949061，验证时印度、缅甸、苏门答腊分别发出 191、174、69 次告警，原始辐亮度为 293、143、123 次。澳大利亚新增两帧的同格命中由 0 增至 1，告警由 50 增至 90。五组告警数和相同逐帧预算的差值绝对值合计由 427 降至 212。融合版在同告警量下只保留澳大利亚新增场景的 1 个同格命中。

独立增加澳大利亚三个未参与选择的夜间时次：03-22 14:00、03-23 14:15、03-24 16:00 UTC。试验窗共有 23 个合格火点参考格，其中 4 个为 10–30 MW。相同逐帧预算下，现有局部热峰和单格自适应均产生 94 次告警，同格命中分别为 0 和 1。新增命中来自 10–30 MW 档。后两窗邻近同一区域，独立性按区域和日期说明。 [跨区阈值对照](results/module1/equal_alarm_holdout/radiance_evidence_adaptive_night_202603.json) · [澳大利亚新增中等强度验证窗](results/module1/equal_alarm_holdout/radiance_evidence_australia_moderate_night.json)

夜间试运行采用单格辐亮度自适应版。原生入口以 `--night-method radiance_adaptive --diurnal-cutoffs -1.350006103515625 1.9490611553192139` 运行；白天分支维持已检验的物理规则。夜间候选单独标记为 `night_radiance_adaptive`，标准回放读取前一帧作为因果背景预热。`module1.fhs` 可用 `--radiance-night-cutoff 1.9490611553192139` 与现有昼间配置组合。夜间试运行阈值需要官方 FHS 和独立无火样本继续校准。

原生入口在印度四帧留出复现 191 个告警和 24/110 同格命中，候选 CSV 的数量及分支标识一致。FHS 入口以真实 03-25 19:45 UTC AGRI 和一份临时编码样例验证了自适应分支及源文件记录，正式业务对照仍依赖真实 FHS 文件。

## 24. 正例—未标注随机森林对照

`module1.pu_forest` 使用相同的 2 km 原生特征和父格 4 km 特征。训练使用 5 帧中的 70 个时差 ≤300 s 阳性，每个模型从同帧有效域的未标注格重采样，排除参考阳性的一格邻近区域。六组森林分别拟合阳性和未标注代理标签后平均排序，每组 40 棵树、最大深度 6。阈值按训练日期之外的校准帧锁定。未标注样本可包含火，分数用于比较排序。 [正例—未标注重采样方法](https://arxiv.org/abs/1010.0772)

| 夜间留出区域 | 参考格次 | 现有局部热峰同格命中 | 随机森林同格命中 |
| --- | ---: | ---: | ---: |
| 澳大利亚 | 115 | 0 | 2 |
| 印度 | 110 | 18 | 4 |
| 苏门答腊 | 14 | 2 | 0 |

两种方法在每个区域分别使用 232、116、60 次告警。森林锁定阈值下三个区域合计只发出 4 次告警，未命中参考格次。现阶段以物理评分为试运行候选，森林留作有可靠背景标签后复核的对照。 [森林留出和训练清单](results/module1/equal_alarm_holdout/pu_forest_night_202603.json)

## 25. 官方 VIIRS 原生判火控制窗

`module1.viirs_clear_support` 在 03-21 十个校准窗口直接读取官方 Collection 2 的二维 `fire mask` 和 `algorithm QA`，与对应的原生 I 波段定位逐样本核验。晴空陆地支持取 FireMask 第 5 类，并检查算法质量、定位质量和陆地标识。候选 FY 格须被同一原生扫描内相邻合格中心构成的网格覆盖，允许时间合格的多个扫描联合覆盖。每次扫描的实际起止时刻都须落在对应 FY 行时中点 ±450 s 内。对潜在火点及邻近格进行排除，另报告 FY 方格外扩 0.1 和 0.2 个标称格宽时的覆盖敏感性。中心网格是连续覆盖的近似，是否具备独立足迹边界误差界和官方 FY 云掩膜另行核验。 [NASA VIIRS 火掩膜和质量码说明](https://earthdata.nasa.gov/s3fs-public/2024-07/VIIRS_C2_AF-375m_User_Guide_1.0.pdf#page=5) · [NASA L1 扫描行时说明](https://oceandata.sci.gsfc.nasa.gov/files/resources/docs/technical/VIIRS_Level-1_DataProductUsersGuide.pdf#page=7)

03-21 的中心网格全覆盖有 4,200 个 FY 格次，方格外扩 0.2 后为 3,703 个。另在 03-10 的 NOAA‑20 条带中，按原生判火质量与时差、先于检测器评分，选取两个不相邻的澳大利亚夜间窗口。两窗属于同一过境。下表均进一步要求 FY‑4B L1 通过当前温度代理与质量筛选，按预先锁定阈值比较。各行是嵌套条件，适用于观测支持内的告警对照。

| 日期／夜间控制域 | 通过筛选格次 | 局部热峰告警 | 辐亮度自适应告警 |
| --- | ---: | ---: | ---: |
| 03-21，C2 中心网格全覆盖 | 1,355 | 2 | 0 |
| 03-21，C2 中心网格覆盖外扩 0.2 | 1,241 | 2 | 0 |
| 03-21，外扩 0.2 且 MVCM 可信晴空 | 619 | 0 | 0 |
| 03-10，C2 中心网格全覆盖 | 3,706 | 0 | 3 |
| 03-10，C2 中心网格覆盖外扩 0.2 | 3,376 | 0 | 2 |

两日期合计在外扩 0.2 条件下，两种方法各出现 2 个告警，告警分别出现在不同的日期。03-10 第一个窗口有 1 个告警只出现在无外扩覆盖口径中，另一个窗口的 2 个告警对外扩距离不敏感。正式误报率仍需要官方 FY 云掩膜、可核验足迹支持和足够多的独立日期。 [原生 C2 覆盖清单](results/module1/equal_alarm_holdout/viirs_clear_support_march21.json) · [03-21 告警明细](results/module1/equal_alarm_holdout/firemask_control_adaptive_night_march21.json) · [03-10 独立日期对照](results/module1/equal_alarm_holdout/independent_firemask_controls_march10.json)

03-10 外扩口径内的两个辐亮度告警相邻。C07 当前空间温差分别为 1.55 和 1.74 K，相对历史则高出 6.16 和 6.71 K，近 15 min 只增加 0.19 和 0.57 K。同一极轨条带里最近的判火中心相距约 61 个标称 FY 网格单位。诊断指向强历史暖偏差和较弱近期升温并存的情形。 [逐格热证据](results/module1/equal_alarm_holdout/march10_adaptive_background_alert_details.json)

回顾性去除历史增益后，03-10 两个控制窗在原锁定阈值下的控制格告警合计由 2 次降至 0。各窗限制为 3 个告警时，两窗合计仍各方案 4 次控制格告警。03-24 16:00 UTC 中等强度验证窗在相同逐帧预算下均命中 1 个参考格，原锁定阈值下去除历史增益使总告警从 30 增至 45。该消融用于明确限制因素，试运行阈值保持原方案。 [历史增益反事实检查](results/module1/equal_alarm_holdout/adaptive_history_contribution_probe.json)

两帧固定热源对照中，沿用各自锁定阈值时，局部热峰和辐亮度自适应分别产生 45 和 57 个告警，并同格匹配 1 和 2 个 MODIS 固定陆地热源。若各取约 1,300／百万有效格次、同为 32 个告警，两者均同格匹配 1/22，一对一邻格匹配为 5 和 4。 [固定热源的锁定阈值和同告警量对照](results/module1/equal_alarm_holdout/adaptive_static_source_control_night.json)

## 26. 登记事件夜间迁移对照

`module1.registered_event_replay` 读取已登记的 03-10 和 03-21 非封存事件。先按登记成员质量、时间误差和夜间几何预选固定 180×180 原生格窗口，每个事件只分给一个实际回放窗。每个日期分别在较低和较高观测角分档中按已登记的合格事件数优先，选用不同空间窗口。选窗阶段使用登记资料和几何，没有使用两套火点得分。

回放时从原 C2 火掩膜与 I 波段定位读取已登记成员，核对原始质量码和数据哈希，按真实 FY 行时重新限定 VIIRS 整扫描时差 ≤300 s，并由 FY 夜间有效域判定是否具有比较条件。相同 FY 格关联多个事件时排除歧义格。以至少同格命中一个有效参照格判断事件检出，额外报告一格邻近诊断。每个场景的告警计入一次，同一事件的多个参照格只计一次事件结果。分别比较两套锁定阈值及逐帧等告警量，按 UTC 日期列出两者都检出、仅一方检出、两者都未检出和无有效参照的事件数。该试验使用登记热事件和名义格中心配对；业务确认依赖后续同场产品、足迹及无火背景证据。 [静止卫星火点产品独立比较方法](https://repository.library.noaa.gov/view/noaa/53332/noaa_53332_DS1.pdf)

首批固定网格选出 24 个登记事件，20 个具有有效参照。第二批增加 7 个按原始质量码、实际时差及 C13 暖背景预筛的登记事件，均具有有效参照。第二批剔除了首批已使用的事件 ID 和同一时次重叠的评分窗口，并在看到候选结果前确定窗口。合计 27 个具有有效参照的事件与 32 个有效事件格。26 个事件的最大单个原生参考火点 FRP 低于 10 MW，另 1 个为 15.15 MW；它在两种口径、两套算法中均被同格命中。该字段用于表明参考强度范围。 [固定网格事件回放](results/module1/equal_alarm_holdout/registered_event_night_transfer.json) · [补充暖背景事件回放](results/module1/equal_alarm_holdout/registered_event_warm_night_transfer.json)

| 夜间对照 | 局部热峰告警 | 自适应告警 | 局部热峰同格事件 | 自适应同格事件 | 局部热峰邻格事件 | 自适应邻格事件 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 按各自锁定阈值 | 440 | 360 | 3/27 | 2/27 | 5/27 | 5/27 |
| 按相同逐帧告警预算 | 395 | 395 | 3/27 | 2/27 | 4/27 | 5/27 |

在两种工作点下，同格命中的事件配对均为共同 2 个、仅局部热峰 1 个、仅自适应 0 个、均未命中 24 个。剩余 4 个登记事件缺少有效 FY 参照。核对所有出现邻格命中的窗口后，多事件窗的不同事件参照中心间最小切比雪夫距离为 10 个原生格，因此一格邻近事件计数没有复用同一告警。日期块仅两个，表中提供配对计数和两套定位口径。锁定阈值下的告警量降低、精确同格少命中和一格事件持平均保留为阶段结果。 [邻格独占性核查](results/module1/equal_alarm_holdout/registered_event_neighbor_attribution_audit.json)

## 27. 地形视差与夜间观测角分流

`module1.event_geometry_audit` 对第 26 节的 16 个窗口复算。用 VIIRS 原生定位的地形高构建地心坐标，沿 FY‑4B 105°E 标称视线投影到原生 2 km 格。以零高程复核该投影与现用 `sweep=y` 标称投影数值一致。55 个登记参照点均有有效高度；把原高度直接当椭球高时，10 个点更换归属格。将高度分别偏移 −100 和 +100 m 后，更换归属格的参照点分别为 6 和 10 个。这三个地形情景均复现名义中心的事件命中数。±100 m 用于灵敏度核验，实际火焰高度、FY 轨道导航误差和光学响应边界还需独立证据。 [FY-4B 定位查找表](https://img.nsmc.org.cn/PORTAL/NSMC/DATASERVICE/AuxiliaryData/FY4B/FY-4B_L1_Lookup_Table_User_Manual-20240227.pdf) · [PROJ 标称投影](https://proj.org/en/stable/operations/projections/geos.html) · [地形与分流回放](results/module1/equal_alarm_holdout/event_geometry_and_vza_gate_night.json)

NASA 当前 VJ203IMG 产品页将高度描述为相对大地水准面，NOAA 较早的 SDR 指南则将其列为椭球高。本地 granule 高度属性仅给出地形高度和米制单位，因此分别检验两种解释。对前者，在原始高度上加本机缓存的 EGM2008 大地水准面起伏，55 个参照点的附加值范围为 −77.42 至 51.71 m，8 个点相对于零高程更换归属格。按逐点取整坐标核对，所有窗口都等价于此前已回放的一种情景，各方法的同格和一格事件合计一致。 [NASA VJ203IMG](https://ladsweb.modaps.eosdis.nasa.gov/missions-and-measurements/products/VJ203IMG) · [NOAA SDR 指南](https://lpdaac.usgs.gov/documents/1334/VNP03_User_Guide_V1.2.pdf) · [EGM2008 灵敏度结果](results/module1/equal_alarm_holdout/event_geometry_egm2008_night.json)

夜间路由使用原工作流的 45° 分档。较小观测角采用局部热峰锁定阈值，较大观测角采用辐亮度自适应锁定阈值。三个方案在登记夜间事件回放上的比较如下；所有方法使用相同基线背景、筛选及参考点，保持各自已经确定的阈值：

| 夜间方案 | 告警格次 | 同格事件 | 一格事件 |
| --- | ---: | ---: | ---: |
| 局部热峰 | 440 | 3/27 | 5/27 |
| 辐亮度自适应 | 360 | 2/27 | 5/27 |
| 按 45° 分流 | 423 | 3/27 | 5/27 |

另外对第 23 节的五组夜间转移回放逐窗核对观测角。每个窗口的原生内部域落在同一分档，因而分流结果可直接取该窗口已测的相应方法。对 326 个火点参照格，局部热峰为 377 个告警、同格 21 个，辐亮度自适应为 650 个告警、同格 32 个，路由为 412 个告警、同格 22 个。两个日期的 4,617 个夜间条件控制格同法复核，三种方案均有 2 个告警。该路由保留低角现有阈值，避免低角混合不同评分单位；试验尚需与真实 FHS 及正式误报条件核对。 [夜间工作点转移](results/module1/equal_alarm_holdout/night_vza_gate_transfer_from_measured_scores.json) · [条件控制格复核](results/module1/equal_alarm_holdout/night_vza_gate_control_transfer_from_measured_scores.json)

使用原昼夜候选配置和 `--vza-radiance-cutoff 1.9490611553192139` 可运行夜间分流试验，输出标识 `diurnal_vza`。低角和高角告警分别采用 `night_peak` 和 `night_radiance_adaptive` 分支标签，白天使用原规则分支。

从原生数据复核了两个正常入口回放。印度 2026-03-25 19:00–20:00 UTC 的低角分支输出 154 个告警格次，同格命中 15/110。澳大利亚 2026-03-24 15:00 UTC 的高角分支输出 46 个告警格次，同格命中 1/44。两次回放的计数、告警明细分支与工作点转移表一致。33 项单元测试通过，临时回放目录已清理。

## 28. 夜间窗口边界复核

以 03-10 15:15 UTC 原生观测为例，在原 180 × 180 窗口、四面各扩 24 格的窗口及沿行列各移 24 格的同尺寸窗口分别回放。在每对窗口共同有效的原生格上，14 格裁边时原规则连续评分一致，局部热峰分别有 482 和 397 格的评分差超过 0.00001，告警格一致。将输出裁边增至 15 格，两个比较域分别有 22,500 与 15,876 个共同有效格，原规则和局部热峰评分及告警均逐格一致。

辐亮度自适应分数按当前窗口估计分位数，增加裁边后仍有窗口依赖。扩窗比较的共同有效格上，两个窗口均报 11 格。平移比较分别报 8 与 10 格，重合 8 格。另用 03-21 21:30 UTC 有效域不完整的一帧核验 16 格裁边，平移窗口的 11,360 个共同有效格中，原规则和局部热峰的评分和告警再次一致，自适应有 6,034 格的分数差超过 0.00001。这批结果支持分块拼接时每边预留并裁去 16 格，使 2 km 输入按偶数边界与 4 km 足迹对齐。自适应方案进入全域校准前需要先确定归一化统计域。 [原裁边对照](results/module1/equal_alarm_holdout/native_window_stability_march10_night.json) · [03-10 增一格裁边对照](results/module1/equal_alarm_holdout/native_window_stability_core_march10_night.json) · [03-21 的 16 格裁边对照](results/module1/equal_alarm_holdout/native_window_stability_core_march21_night.json)

## 29. 夜间登记事件的 C07 单证据对照

使用 `module1.event_geometry_audit --compare-c07` 在第 27 节的 16 个原生窗口重放 31 个登记事件。27 个事件有合格参照，两种 C07 评分均可取得有限的同格和一格范围最大值。单证据用原生格 C07 相对局地背景的亮温增量，或按局地辐亮度尺度归一化的增量。候选只在正异常格发报。逐窗以已锁阈局部热峰的实际告警数为预算上限。遇到阈值并列采用严格超阈，实际告警可略低于预算。这样比较排序效果，C07 单证据阈值随窗口计算。

| 夜间证据 | 实际告警格次 | 同格命中事件 | 一格内命中事件 |
| --- | ---: | ---: | ---: |
| C07 局地亮温增量 | 438 | 1/27 | 1/27 |
| C07 局地归一化辐亮度增量 | 435 | 2/27 | 4/27 |
| 局部热峰联合证据 | 440 | 3/27 | 5/27 |

27 个事件中，同格亮温增量和辐亮度增量分别有 7 个与 5 个没有正异常。一格内两种评分均可找到正异常，但事件一格范围最大值达到各自窗口单格 P99 的分别只有 6 个和 8 个。P99 诊断含并列值，事件取有效邻域最大值，其比例不作为误报率。归一化辐亮度独有一例一格内命中，局部热峰独有两例。26 个事件的最大单条原生 VIIRS 火点 FRP 低于 10 MW。当前实样支持保留联合局部热峰作为夜间试运行方案，并以一格内热信号和同格告警分别跟踪弱火的可检出性与定位。 [C07 逐事件实测](results/module1/equal_alarm_holdout/registered_event_c07_support.json)

## 30. 同场云掩膜、历史支持与地类接入

CLM 配对使用星下点、扫描起止时刻和原生 4 km 全圆盘网格。同场文件可使用不同于 L1 的版本号。目录内出现同场多个 CLM 时须选定一个版本。仅 `CLM=3` 且 `DQF=1` 的格次进入晴空支持。产品的可能晴空类 `CLM=2` 未通过空间均一性检验，正式评估保留这一筛选条件，并在实样中另核对它对火点参照覆盖的影响。 [国家卫星气象中心 CLM 产品说明](https://img.nsmc.org.cn/PORTAL/NSMC/DATASERVICE/OperatingGuide/FY4B/FY-4B_Product_Instruction_AGRI_CLM.pdf#page=9)

两份已下单的 FHS 时次及两份 03-21 的 VIIRS 控制时次均有本地 2 km/4 km L1 配对。根据现有 L1 档案，四帧的候选主方案若能走完整历史路径，最多涉及 193 个不重复同场 CLM 产品，包含四份目标帧。试验性辐亮度分支加前序一帧预热后最多涉及 344 份。已检查的本地目录未找到这些 CLM 文件。以 C13 代理实跑两份 FHS 目标时次分别读入 75 和 65 对 L1，文件时刻逐一吻合。少量同场 CLM 可用于验证目标筛选和历史缺失回退，完整证据组合对照还需足够的历史晴空支持。 [四个目标时次及依赖清单](results/module1/equal_alarm_holdout/clm_dependency_inventory_202603.json)

`module1.landcover` 以同星下点的官方导航表核对网格，把有覆盖的局地 WorldCover 2021 v200 瓦片接到现有 `--landcover` 入口。每个 FY 原生格取 8 × 8 个扫描角子格采样，区分乔木与红树林、低植被、耕地、裸地、建成区五类。子格全部覆盖、陆类超过半数且陆地主类无并列时记录类别。水体、雪冰、覆盖不足及并列格置零。生成的数组保留全圆盘形状，局地窗之外保留为未知。局地样例结果用于验证地类处理，输入是 2021 年地表分类。 [ESA WorldCover v200 数据说明](https://esa-worldcover.org/en/data-access)

2026-03-21 03:30 UTC 伊朗真实 L1 小窗中，2,496 个原生格有 2,236 格完成子格覆盖，2,217 格分配了地类。导航对齐最大偏差 0.0072 格。诊断核心区的有效格从 472 变为 471，471 个共同有效格中 202 个评分发生变化，告警均为 1 个。再用临时的目标帧 CLM V0002 样例验证读入、低质量排除和历史缺失回退，程序识别了跨版本配对，77 个历史来源均为缺失 CLM，达到至少三天晴空历史的格次为零。临时栅格和编码样例已清理。 [WorldCover 和 CLM 入口验证](results/module1/equal_alarm_holdout/worldcover_and_clm_ingestion_march21.json)

## 31. 夜间中等及较强火点的迁移检验

用 `module1.night_strength_audit` 将 2026-03-01 至 03-07 UTC 的夜间 VIIRS 植被火点按真实 FY‑4B 行时配对，预选要求秒级时差至多 300 s、FY 太阳天顶角至少 95°。先选原生参考点 FRP 至少 10 MW 的格，优先选含更多 ≥30 MW 锚点的 180 × 180 格窗口。在两个观测角分层各取四个不同日期的场景，所有窗口互不重叠。排除已用于固定热源开发的 03-01 00:15 与 03-02 06:15 UTC。选出的八个窗口在读取目标辐射及计算检测分数前写入清单。部分日期的影像此前曾作为因果历史输入。 [预登记场景与源表前缀哈希](results/module1/equal_alarm_holdout/night_strength_20260301_07_selection.json)

按共同有效域计算锁定阈值和逐帧每百万有效格次 1,300 个告警的对照，输出同格和同帧一对一邻格命中。回放配对使用 ≤300 s 时差，格内强度沿用同平台、同分钟去重合计 FRP，另报告观测角及历史充分性。87 个夜间配对格次中，81 个通过 FY‑4B L1 与 C13 温度代理筛选。按格内合计强度分组，`<10`、`10–<30`、`≥30 MW` 分别有 56、9 和 16 个格次。全测试域共有 146,852 个有效格次，其中 81 个火点参照格次里有 18 个达到至少三天晴空历史。03-03 19:00 UTC 的冷背景窗口没有格通过现有筛选，保留在回放清单中。

| 方法与工作点 | 告警格次 | 同格命中／81 | 一格内一对一命中／81 | ≥30 MW 同格命中／16 |
| --- | ---: | ---: | ---: | ---: |
| 原规则锁阈 | 51 | 9 | 19 | 7 |
| 局部热峰锁阈 | 157 | 15 | 28 | 9 |
| 辐亮度自适应锁阈 | 176 | 13 | 29 | 9 |
| 按 45° 分流锁阈 | 88 | 13 | 27 | 9 |
| 原规则按逐帧预算 | 186 | 13 | 25 | 8 |
| 局部热峰按逐帧预算 | 188 | 15 | 31 | 9 |
| 辐亮度自适应按逐帧预算 | 188 | 13 | 27 | 9 |

局部热峰锁阈在 `<10`、`10–<30`、`≥30 MW` 组的同格命中分别为 3/56、3/9、9/16。同样 188 个告警格次时，局部热峰比辐亮度自适应多命中 2 个同格参照和 4 个一格内参照。轮流剔除任一 UTC 日期后，同格差值为 0 至 2 个，邻格差值为 1 至 4 个。分流方案的总告警优势集中在 03-02 23:30 UTC，去掉该日后，局部热峰与分流分别报 44 与 53 格、同格命中 14 与 13 格。保留局部热峰作为夜间试运行方案。上述分母来自按火强预选的格次，不用于估计全体火事件或业务误报率。03-04 22:15 UTC 有 6 个有效参照格次，其中 3 个达 30 MW，可作为补充夜间 FHS 正例对照的候选时次。 [锁定阈值与逐窗回放](results/module1/equal_alarm_holdout/night_strength_20260301_07.json)

## 32. C07 跨尺度聚合与光谱量化核查

NSMC 的逐通道表给出 C07 原生标称分辨率为 2 km，官方 L1 另发布 4 km 网格。用 `module1.c07_aggregation_audit` 核对本地 105.0°E 下 15 个配对窗口。在四个 C07 子格与发布父格均有效的 173,138 个 4 km 格内，发布整数 DN 全部等于原生 2 × 2 DN 算术均值向下取整。有效行的父格行时中点与两条子格行时中点的均值一致。两尺度的 C07 定标系数和亮温查找表一致。实测关系约束的是发布数据的标称分块和量化，C07 地面点源空间响应及跨通道相对配准仍需独立观测。 [NSMC 逐通道仪器参数](https://www.nsmc.org.cn/nsmc/en/theme/FY4B_instrument.html?type=3) · [NSMC 105.0°E 标称定位](https://img.nsmc.org.cn/PORTAL/NSMC/DATASERVICE/AuxiliaryData/FY4B/FY-4B_L1_Lookup_Table_User_Manual-20240227.pdf#page=1) · [逐窗原始 DN 比对](results/module1/equal_alarm_holdout/c07_2km_to_4km_quantization.json)

C07 定标斜率为负，DN 向下取整使发布父格辐亮度略高于连续聚合，平均相差约 0.375 个码值步长、最大约 0.75 个步长。所有共同有效格中最大亮温差为 2.84 K，位于现有 C13 温度代理筛选排除的冷背景窗口。北缘窗口还有 81 个发布父格对应不完整的子格组，保留四子格完整的现有准入条件。没有观测到四子格完整的饱和样本，饱和区域的结论待补。以 C13、几何和耀斑代理形成相同支持域后，单独的光谱门槛有少量边界翻转。绝对通道同时要求 2 km C07 高温，该支路在原始检查中未翻转。

在两个印度白天强火窗口和两个早期夜间窗口中，以原候选锁定阈值做成对因果回放。对照仅在两种 C07 值都有效时使用发布的 4 km 亮温，保持共同支持域与原生 2 km 高温判断，并重新计算光谱背景。回放内 4 km 温差的最大改变量为 0.2925 K。四窗共有 92,056 个通过筛选的 2 km 格次，规则各支路及昼夜候选告警逐格一致，昼夜候选共 77 个告警格次。试运行保留连续辐亮度等权聚合后再转亮温。 [成对因果回放](results/module1/equal_alarm_holdout/c07_quantization_alarm_impact.json)

## 33. 夜间控制格工作点的跨日期迁移

`module1.control_calibration` 复用第 25 节的同期 VIIRS 原生清晰陆地中心网格条件，并保持外扩 0.2 个 FY 原生格和 C13 代理筛选。按日计算经验工作点，将一个日期的阈值原样应用于另一日期。主要对照使用两日都覆盖的 `VZA ≥45°` 层。3 月 10 日有 3,376 个控制格次，角度约为 55–59°；3 月 21 日有 413 个高角控制格次，角度约为 67–69°。3 月 21 日另有 828 个低角控制格次，用于全样本敏感性对照。跨日、跨区和角度分布同时变化，统计单位保留在各窗与日期。

经验工作点取控制数乘 0.1% 或 0.5% 后向下取整，严格以分数高于阈值时发报。并列格保守排除。有效格上的无候选分数仍计入观察分母。0.1% 在 3 月 21 日高角度样本中对应零告警预算，使用当日观测的最高有限分数作为经验零告警阈值；其跨日结果仍通过真实分数检验。正式误报率使用独立光学支持、同期官方 CLM 与核验无火标签。

原小窗回放复现了原有控制格计数和两套锁阈告警。局部热峰在 3 月 10 日按 0.1% 与 0.5% 确定的阈值，应用到 3 月 21 日高角控制后分别告警 20/413 和 32/413。反向应用时两档均为 0/3,376。原小窗大小随控制区变化，保留作归一化尺度敏感性对照。 [原控制窗迁移结果](results/module1/equal_alarm_holdout/night_conditional_workpoint_transfer.json)

将评分窗口统一为第 31 节的 180 × 180 格，保留原控制格掩膜和计数。同样的测试在高角层得到以下越阈计数。分数各自在源日求阈值。

| 方法 | 工作点 | 3 月 10 日 → 3 月 21 日 | 3 月 21 日 → 3 月 10 日 |
| --- | ---: | ---: | ---: |
| 局部热峰 | 0.1% | 20/413 | 0/3,376 |
| 局部热峰 | 0.5% | 32/413 | 0/3,376 |
| 辐亮度自适应 | 0.1% | 1/413 | 1/3,376 |
| 辐亮度自适应 | 0.5% | 3/413 | 15/3,376 |

统一窗口后，局部热峰的跨日偏移仍存在。辐亮度自适应的目标日告警比例更接近这组条件工作点，同时仍随统计窗口变化。实际高角范围和区域不同，不能用两日期结果给全域统一阈值作保证。 [统一 180 格窗口的迁移结果](results/module1/equal_alarm_holdout/night_conditional_workpoint_transfer_180.json)

随后原样应用 3 月 10 日高角阈值于第 31 节已登记的四个高角火点窗口。三个窗口有有效参照，合计 59,244 个有效 FY‑4B 格次与 27 个参考火点格次。保持每个窗口的 180 × 180 格评分范围，表中一格内匹配采用同帧一对一分配。

| 候选与阈值来源 | 告警格次 | 同格命中／27 | 一格内命中／27 |
| --- | ---: | ---: | ---: |
| 局部热峰原锁阈 | 130 | 6 | 14 |
| 局部热峰条件 0.1% | 781 | 8 | 22 |
| 局部热峰条件 0.5% | 2,443 | 8 | 23 |
| 辐亮度自适应原锁阈 | 61 | 4 | 13 |
| 辐亮度自适应条件 0.1% | 135 | 4 | 13 |
| 辐亮度自适应条件 0.5% | 409 | 5 | 16 |

局部热峰在 0.1% 条件工作点多获得 2 个同格命中，同时增加 651 个告警格次，而且其 3 月 21 日高角控制越阈率为 4.84%。辐亮度自适应放宽到条件 0.1% 后增加 74 个告警格次，命中数一致。保持试运行锁定参数，跨日期条件阈值作为迁移诊断记录。 [高角火点回放](results/module1/equal_alarm_holdout/night_control_cutoffs_positive_transfer.json)

## 34. 固定规则和局部热峰的区域分块推理

`module1.tiled_rule` 复用原来的因果回放。`--window` 是最终发布的原生 2 km 行列范围，`--core-size` 控制块的最大核心尺寸。每块额外读取各边 16 格作为背景证据，按合格核心汇总逐帧观测计数和告警，候选保留原生全盘行列号。选用 `--diurnal-profile` 时使用原昼夜候选锁定配置。分块覆盖固定规则与局部热峰，依赖窗口分位数的辐亮度自适应继续走单窗试验入口。正式掩膜、地类和仅用于诊断的温度代理沿用 `module1.rule` 的输入规则。

盘缘的经纬度投影非线性会让 2 km 子格经纬度均值偏离 4 km 父格坐标。导航检查改为分别把两份 LUT 反投影到同一个 2 km 标称坐标系，4 km 父格在相应 2 × 2 子格的半格中心。对 105.0°E 实际全圆盘 LUT 按最大 224 格核心划分 625 块，其中 517 块有 `VZA <80°` 的格次，108 块不进入辐射回放。核对所有 517 个读取窗口，两尺度的最大偏差均小于 0.01 个 2 km 格。全盘最外侧的 16 格上下文条带没有满足观测角条件的格次。这一步核查了全圆盘布局和定位。 [全圆盘导航查验](results/module1/equal_alarm_holdout/tiled_rule_full_disk_navigation.json)

实际辐射回放包含印度白天两个连续时次及一个高观测角夜间火点窗。两个区域各按四块输出，用同一面积的整窗核心作参考，共 65,268 个有效格次。所有判据的逐帧告警数相同，昼夜候选输出的 71 条告警在全盘格坐标和 CSV 证据字段上逐条一致，每个格次只发布一次。西侧盘缘窗口通过新定位检查，温度代理筛选后有效格数为零。盘外角窗按观测角跳过并输出零计数。单帧整盘的实际测试见第 35 节，连续序列吞吐仍待核验。 [真实分块拼接复核](results/module1/equal_alarm_holdout/tiled_rule_seam_verification.json)

## 35. 分块时复用整盘压缩通道的解码

对 2026-03-22 08:15 UTC 实际 HDF 检查块布局，2 km C07 与 4 km C07、C13 均各用一个全盘 gzip 块。逐块直接读取小窗会重复解压同一个原始数据块。`module1.tiled_rule --raw-cache-mib` 可按次启用内存缓存。每个已解码通道只保留指定区域加上下文的原始整数码值；每块仍沿用原有定标、QA 和逐行时刻。缓存按实际占用保留最近使用的条目，输入文件版本在回放间发生变化时中止，缓存随运行结束释放。原始卫星档案按只读方式访问。

该参数限制驻留的 DN 缓存，同一进程内的解压临时内存、特征栈与历史状态另计。三通道合计的全圆盘原码约为每个扫描 86.4 MiB；区域缓存只保留区域覆盖，历史台账决定同时需复用的扫描个数。默认值 0 保留逐窗读取，运行汇总记录缓存峰值、命中和装入次数。

在 360 × 360 格印度样窗对 2026-03-22 08:15 UTC 的真实观测和十天因果背景开展交错对照。各次使用新进程，Windows 文件缓存保留。四块、无 DN 缓存的两次墙钟中位数为 74.05 s，四块、有缓存为 24.14 s，快约 3.07 倍。缓存实际峰值为 33.4 MiB、装入 228 次、命中 684 次，进程峰值工作集约 379–381 MiB。同区域不分块、无 DN 缓存一次为 21.87 s，进程峰值工作集约 586 MiB。五次回放均覆盖 127,892 个有效格次，214 条告警在全盘坐标和全部证据字段上逐条一致。 [区域性能及候选一致性实测](results/module1/equal_alarm_holdout/raw_dn_cache_regional_benchmark.json)

2026-03-22 06:00 UTC 完成一帧 105.0°E 整盘诊断。最大核心 800 格，49 个块中回放 45 个，4 个因观测角跳过。读取 75 对目标及因果背景 L1，最终有 15,732,207 个有效格次与 163,938 条候选告警。DN 内存缓存装入 225 个通道裁片、命中 9,900 次，峰值 6.33 GiB。按临时回放目录创建与程序写完汇总的时刻估计，单帧约 15 分 33 秒。检测入口成功完成，候选逐行坐标与唯一性检查已执行。额外要求同一帧同时出现昼夜告警的测试断言在汇总写出后失败，精确墙钟记录和进程峰值工作集因此未留存。保留独立监视捕获的汇总，临时候选文件已清理。该轮使用 C13 云代理，告警数用于整盘运行诊断。 [整盘完成记录](results/module1/equal_alarm_holdout/raw_dn_cache_full_disk_diagnostic.json)

在同一个 360 × 360 印度窗口补测 03-22 08:15 和 08:30 UTC 两帧。每种方法均开启 256 MiB DN 缓存限额，按分别、合并、合并、分别的顺序计时，不主动清除 Windows 文件缓存。四次运行覆盖 216,800 个有效格次，344 条候选与逐帧汇总完全一致。分别回放两次用时 104.84 和 49.40 秒，两次合并为 46.25 和 45.76 秒。合并后的解压次数为 444，分别回放为 456。首轮明显较慢，时间受系统文件缓存和并行读取影响。后续比对中，本窗口合并回放约少用 3–4 秒。全圆盘连续回放的吞吐和内存仍须在多帧整盘上实测。 [连续两帧基准](results/module1/equal_alarm_holdout/raw_dn_cache_adjacent_scan_benchmark.json)

仅按档案文件名核对封存期规模，03-26 至 03-31 UTC 各日的 2 km／4 km 同场对数分别为 92、93、92、93、91、92。若按上述单帧 933 秒估算，完整 553 帧约需 143 小时串行计算。该外推未计同期产品等候、正式掩膜处理或连续帧复用，封存载荷保持未读。

## 36. 同场 FHS 对照中的核验背景误报统计

按 FY‑4B FHS 格式说明 V1.0.2，质量码 0 表示好像元，1 表示有条件可用，2 表示越界，3 表示无值。对照主口径使用好像元。早期合成联调沿用了 CLM 的质量码，入口已纠正并重跑联调。已到件 FY‑4B CLM 文件自身的质量属性确认 `DQF=1` 表示有效检索。G 盘另有旧 FY‑4A 的历史 FHS，抽查三份的 159 个标记火点均为 `DQF=0`；这批文件用于质量码对照，业务验收使用同场 FY‑4B 产品。 [FY‑4B FHS 格式说明 V1.0.2 第 9 页](G:/01_FY卫星档案/FY4B/AGRI/04_产品手册/FY-4B_AGRI_L2_FHS_NOM_2000M_V1.0.2.pdf)

现有 `module1.fhs` 增加 `--verified-background`，接收由独立极轨覆盖、同步晴空和足迹证据核验的无目标火格。CSV 字段为 `scan_utc`、`subpoint`、`row_2km`、`col_2km`、`label` 和 `background_class`。行列为零基原生 2 km 坐标，`label` 为 0。背景类型使用 `clear_land`、`hot_bare_land`、`cloud_edge_clear`、`persistent_industrial_source`，分别对应常规晴空陆地、热裸地／高温岩石、云边晴空和非目标持久工业热源。入口按扫描时间和星下点配对，并记录输入文件哈希。已有基于火点表的运行继续使用原接口。

核验统计使用有官方 CLM 和地类筛选的回放。只在 FY‑4B 候选可评价且 FHS 有效的共同区域计算。将离原生评分核心一格以内的正例也纳入缓冲排查，再剔除已匹配参考火点及其一圈邻格。FHS、锁阈候选和等告警量候选使用同一批核验背景，报告 `FP`、`TN`、分母和误报率。按背景、昼夜与观测角分层，跨扫描用总分子除以总分母。分母为零时误报率为空值。等告警量阈值仍在原共同观测域内求取。

使用一帧真实 L1 与局地 WorldCover，配合临时编码的 FHS、CLM 和参考标签完成入口联调。11 个模拟背景格排除 1 个 FHS 无效格和 2 个参考火点缓冲格，各背景类保留 2 格；其中一个缓冲格由评分核心外一格的参考点触发。另验证不同星下点隔离、重复格拒绝和零分母处理。工程测试样例已清理。 [对照入口联调记录](results/module1/equal_alarm_holdout/fhs_verified_background_ingestion_fixture.json)

同一入口也支持 `--weather-background-points`，用于用户确认的晴空无记录火背景。它从同场官方 CLM 晴空、地类有效及 FHS 与候选共同覆盖的陆地格开始，逐行按 ±450 s 排除 VIIRS 和 MODIS 所有置信度、类型的火点记录及其一格邻域。另排除评价正例的缓冲格。输出保留晴空陆地总体、昼夜与 45° VZA 分层，共同分母记为 `operational_catalog_absence_background_cells`。独立核验 CSV 的四类背景指标通过 `--verified-background` 获取。缺少与 FHS 完全匹配的目标 CLM 时，天气背景模式报出对应扫描。

用 03-21 03:30 UTC 真实 L1 和临时构造的 CLM、FHS、地类及两套火点表通过联调。一条参照火点、一条低置信 MODIS 报火和一条晴空无记录告警均进入 FHS 共同观测域，另有一条模拟告警被 FHS 质量筛选拒绝。469 个天气背景格内只计入最后保留的 1 条告警，参照命中仍为 1 个。目标 CLM 缺失时入口正常拒绝。样例与中间产物已清理，实样评估等待同场数据。

同一入口的 `--event-members` 接收预登记火事件成员表，字段为 `scan_utc`、`subpoint`、`row_2km`、`col_2km` 和 `event_id`。按统一的原生行时配对和共同有效域核验成员，每个坐标只归属一个事件，同一事件在多个时次的同格命中合并计数。输出锁阈候选与 FHS 的四类配对结果。共同天气背景另提供同场等背景告警数的诊断工作点，对原昼夜锁定阈值施加同一偏移，保守处理并列分数。逐场估算的偏移用于比较可达性能，另汇总有背景支持场景的配对事件。正式工作点使用独立校准。

目标扫描官方 CLM 到件、较早的 CLM 尚不完整时，可用 `--history-cloud-proxy` 补齐一次诊断对照。该选项要求每个目标扫描的同场官方 CLM 与地类栅格，较早扫描缺少 CLM 时才使用 C13 温度筛选，结果记录所用云筛选来源。由此可在真实 FHS 与目标 CLM 到件后先检查检出能力，并区分历史云掩膜来源对锁阈结果的影响。

优先复核有独立参考支持的时次。03-21 19:15 UTC 的两块夜间窗口共有 8 个具有效锚点的登记事件。03-24 04:15、04:45 UTC 的东北白天窗口在开发留出中分别有 1,627 和 1,531 个已配对参考格次。04:30 的同区扫描可复核背景告警。这批场景先用于同场诊断，第一阶段用未参与调参的同场样例判定是否达标。 [夜间事件锚点](results/module1/equal_alarm_holdout/registered_event_weak_confirmation_latency.json) · [白天参考格次](results/module1/equal_alarm_holdout/weather_rule_weak_confirmation.json)

第一阶段用 `module1.fhs --phase day` 和 `--phase night` 分别形成两组对照。每次以对应太阳天顶角筛选共同支持域、参考火点、背景和告警，避免一侧的表现影响另一侧的结论。

本项目后续 FY 卫星数据使用 FYDataService 下载，保存到现有 G 盘 FY 档案。FY‑4B AGRI 的档案根目录为 `G:\01_FY卫星档案\FY4B\AGRI`。优先补齐昼夜 FHS 对照所需的同场产品，文件按星下点、名义扫描起止时刻和分辨率与本机 L1 配对。

FYDataService 2.2.4 的本机注册信息和客户端入口未显示命令行下载或导入订单清单的功能。卫星中心另提供就绪订单的文本文件列表，可在无界面环境中按列表批量下载。本机 `curl.exe` 支持 HTTPS 和 FTP，可作为下载工具。该途径需要有效的官方文件列表，本机尚未找到这批 FHS 和 CLM 的可用清单。 [国家卫星气象中心批量下载说明](https://data.nsmc.org.cn/DataPortal/cn/support/faq.html#download)

第一阶段独立样例固定在 03-28 和 03-30 UTC。先按真实 FY 行时匹配 VIIRS 参考，在各日预定观测角范围内以目录火点空间组数选择窗口。登记阶段只读取 L1 行时和独立火点表。两天白天优先下载 07:00 和 03:15 UTC 对应的 FHS 与 CLM，云筛选前各有 181、40 个高置信参考格次。夜间优先下载 18:45 和 18:00 UTC 对应的 FHS 与 CLM，两窗在云筛选前各有 1,568、86 个标称或高置信参考格次。另保留同两天高置信专窗作为复核。清单固定原生窗口、候选配置哈希及对照产品的扫描标识。 [独立验收样例清单](results/module1/equal_alarm_holdout/fhs_phase_holdout_preregistered.json)

2026-12-04 检出 FYDataService 下载目录 `G:\01_FY卫星档案\初始下载\Q202612041352295133` 已有 181 份 03-30 至 03-31 UTC 的 CLM，均可按扫描标识匹配本地 L1。03-30 的两份优先验收 CLM 已到，03-28 的两份及第 13 节列出的开发小窗 CLM 暂未到件。抽查真实产品元数据和盘外小窗读入通过，登记验收窗内的数据保留到独立对照。

对这批 CLM 逐份打开文件并核对目标、形状、质量属性和创建时刻，178 份通过。03-31 00:30、04:30 和 11:45 UTC 的三份文件长度小于各自 HDF5 头记录的长度，重下后需复验。通过检查的 178 份中，CLM 比配对 2 km／4 km L1 中较晚者的产品创建时刻晚 160–597 秒，中位数 308 秒。170 组相邻 15 分钟扫描中，前一帧 CLM 均早于当帧配对 L1 的创建时刻。首报回放以当前 L1 和 CLM 中较晚的产品创建时刻起算，并继续核查逐行时序。此次只读产品头，验收场景的云类和热信号均保留到正式回放。

同场小窗可通过 `module1.landcover --natural-earth-land ZIP` 生成二值内陆支持栅格，再供 `module1.fhs --landcover` 使用。六个登记样例的陆地、观测角、昼夜及同期火点预核验已完成。四个优先样例在目标 CLM 和 FHS 筛选前分别有 19,237、21,614、15,560、22,415 个陆地无近邻目录火点格次。夜间增样窗口的参照均为标称置信，另用高置信专窗检查结论。预核验只用于检查样例支持，正式比较采用共同晴空有效域。 [陆地与火点预核验](results/module1/equal_alarm_holdout/fhs_phase_holdout_preregistered.json)

阶段候选已具备固定规则和昼夜局部热峰的实测、试运行配置及整盘推理。业务对照仍需要同场 FHS、目标及相关历史 CLM。可按第 37 节的天气口径构建晴空背景，用实样确定昼夜与观测角工作点，比较业务产品、规则、RF 和 U‑Net，冻结配置后再运行封存盲测。封存载荷保持未用。 [FHS 订单入口](https://data.cma.cn/user/order-search) · [卫星中心 CLM 目录](https://data.nsmc.org.cn/DataPortal/cn/data/dataset.html?dataTypeCode=CLM&instrumentTypeCode=AGRI&satelliteCode=FY4B)

本轮同时尝试从已授权的 NodeDA 和 node11 归档复用同场产品。两台节点默认 SSH 均在握手阶段超时，配置中的备用路线也未返回已验证的节点主机名，PKU 后台连接主机当前不可用。现有两份订单在气象数据网仍显示等待。后续复查见第 37 节。

## 37. 按天气和同期火点表构建晴空背景

按用户确认，背景以天气条件和同期火点表筛选。`module1.negative_support --weather-land-zip` 复用 Natural Earth 陆地掩膜并向内留两格，采用 FY‑4B 同场官方 CLM 或现有 C13 ≥270 K 云代理。按 FY 真实行时，在 ±450 s 内排除所有置信度和类型的 VIIRS、MODIS 目录记录，再排除其八邻格。报告 275 K 子组作为温度条件的灵敏度对照。该入口可直接使用全球 MODIS 三月 ZIP，无须逐条原生极轨扫描文件。 [NASA FIRMS 下载入口](https://firms.modaps.eosdis.nasa.gov/download/create.php) · [Natural Earth 陆地数据](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-land/)

| 测试窗口（UTC） | 晴空无记录火格次 | 原规则告警 | 昼夜候选告警 |
| --- | ---: | ---: | ---: |
| 03-20 04:00–06:00，中南半岛 | 338,237 | 390（0.115%） | 969（0.286%） |
| 03-25 19:00–20:00，印度 | 90,722 | 49（0.054%） | 130（0.143%） |
| 03-24 18:00–19:00，苏门答腊 | 46,416 | 13（0.028%） | 41（0.088%） |

合计回放 16 帧，1,441 个原本通过陆地和天气筛选的格次因同期目录火点或邻格而排除。三组采用 C13 云代理，晴空背景告警比例按格次呈现。275 K 子组的候选结果分别为 965/328,127、130/89,494 和 41/46,416。 [中南半岛](results/module1/equal_alarm_holdout/weather_modis_background_indochina_20260320_day.json) · [印度](results/module1/equal_alarm_holdout/weather_modis_background_india_20260325_night.json) · [苏门答腊](results/module1/equal_alarm_holdout/weather_modis_background_sumatra_20260324_night.json)

2026-12-04 复核时，通过现有 Tailscale 路由已成功登录 NodeDA 和 node11。两节点可读的 `/workdir/zylin/data/GeoStationary` 归档指向相同备份目录，已查到 GOES‑18。另检查了本人数据、产品、归档和天气目录，未发现 FY‑4B 同场 CLM 或 FHS。节点 MODIS 年度点表查到 2025 年。2026 年三月 MODIS 使用先前 NASA FIRMS 订单的全球月份包。

从 NOAA 公共归档按字节范围读取两份同期 Himawari‑9 AHI 云掩膜的小窗。以公开经纬度进行最近格匹配，FY 行时处于对应的 AHI 全盘扫描区间。中南半岛 03-20 04:30 UTC 的 42,998 个代理背景格中，18,526 个为 AHI 晴空。苏门答腊 03-24 18:00 UTC 的 11,646 个代理背景格中，9,448 个为 AHI 晴空。两组晴空交集的候选告警分别为 44 和 6 个。正式云筛选优先使用 FY‑4B CLM。 [AHI 云掩膜对照结果](results/module1/equal_alarm_holdout/weather_himawari9_cloud_mask_crosscheck.json) · [NOAA Himawari 开放归档](https://registry.opendata.aws/noaa-himawari/)

使用重新登录的中国气象数据网会话完成验证码，已提交 03-21 19:15、19:45 UTC 的两份夜间 CLM 和 03-20 04:00–05:45 UTC 逐 15 分钟的八份白天 CLM。两批都处于等待状态，原两份 FHS 订单也仍等待。 [中国气象数据网订单](https://data.cma.cn/user/order-search)

## 38. 晴空背景监督下的规则、随机森林和双路 U-Net 对照

`module1.supervised` 复用原生多尺度特征、逐行配对、局部热峰及第 37 节的晴空背景。相同的 13 个原生 2 km 特征和 6 个原生 4 km 特征供逐像元逻辑回归、随机森林、双路 U-Net 使用。正例为高或标称置信的 VIIRS 植被火点。同期无 VIIRS 或 MODIS 目录火点的晴空内陆格标为背景。排除已知火点及其一格邻域，其余未进入任一类的格次不参与监督。原规则与昼夜物理候选在同一支持域核对。

双路 U-Net 在本地 GPU 用 64 × 64 和 32 × 32 的配对切片训练。训练时按含火、较难背景、普通背景抽取约 50%、30%、20%，较难背景为代理云边或较暖格。用掩膜 Focal Loss 屏蔽未知格，分别计算火点和背景损失以减轻稀有正例被大量背景梯度压制。校准和留出在整个试验窗推理。0.1%、0.5% 工作点在校准期晴空背景上确定，阈值原样应用到留出；额外报告按各帧既有物理候选告警量对齐的排序对照。背景告警口径采用本项目确认的天气与目录筛选。

白天训练使用中南半岛西部 03-13、03-14、03-16，校准使用同区 03-19，跨区留出使用中南半岛东部 03-22、03-24。夜间训练在苏门答腊 03-12、03-16，校准在中南半岛东部 03-19，跨区留出在印度中部 03-25。各日期均为 UTC，划分间距至少 48 小时。此前已用这些区域做过物理候选诊断，本轮为按相同观测回顾性比较新增监督模型。03-26 至 03-31 UTC 的封存观测未参与。

| 按原候选逐帧告警预算对齐 | 白天告警／同格／一格内，1,578 格 | 夜间告警／同格／一格内，110 格 |
| --- | ---: | ---: |
| 原规则评分 | 2,005／188／366 | 154／13／17 |
| 昼夜物理候选 | 2,005／188／366 | 154／15／23 |
| 逻辑回归 | 2,005／39／70 | 154／1／1 |
| 随机森林 | 2,005／44／156 | 154／5／11 |
| 双路 U-Net | 1,993／61／125 | 154／7／17 |

白天训练有 553 个正例，物理规则在两个 UTC 留出日均获得更多同格及一格内命中。用源日 0.5% 阈值时，物理规则在白天留出报 1,463 格，同格命中 167/1,578，晴空背景告警率为 0.315%；按原工作点报 2,005 格、同格 188/1,578、晴空背景告警率为 0.460%。夜间初试只有 12 个合格训练阳性，既有物理候选检出更多同格格次。 [白天原始结果](results/module1/equal_alarm_holdout/weather_supervised_day_comparison.json) · [夜间原始结果](results/module1/equal_alarm_holdout/weather_supervised_night_comparison.json)

夜间扩样从第 31 节加入 7 个早期窗口，排除与校准图块重叠的 03-07 19:30 UTC，训练阳性增至 82 格。校准与留出保持原窗口和日期，代码重放验证物理参考结果完全相同。在同为 154 个告警格次时，扩样后的逻辑回归、随机森林和双路 U-Net 分别同格命中 11、7、10 个，一格内命中 20、19、18 个。局部热峰为 15 个同格和 23 个一格内命中。源日 0.1% 设定下，扩样 U-Net 在目标日告警 2,180 格并命中 34/110，同期晴空背景越阈率为 2.320%；局部热峰报 219 格、同格命中 23/110、背景越阈率为 0.202%。学习方法的高告警工作点须进一步校准。 [夜间扩样结果](results/module1/equal_alarm_holdout/weather_supervised_night_expanded_comparison.json)

模块 1 第一阶段的试运行算法采用原生 C07 局地背景、因果历史及共同 4 km 光谱证据，白天使用物理规则余量，夜间使用局部热峰联合评分。用于试运行的现有配置带固定阈值；跨区域工作点须结合官方 CLM、同场 FHS 比较和未用于选择的封存时段评估。 [当前试运行配置](results/module1/equal_alarm_holdout/diurnal_candidate_profile.json)

## 39. 双路 U-Net 原生 4 km 辅助波段消融

`module1.supervised --auxiliary-bands` 在原网络上分别比较 C08 和 C14。C08 输入为 `(BT08−BT13)/12`，C14 输入为 `(BT13−BT14)/4`，亮温差均在原生 4 km 网格计算。每组另加该辅助输入的有效标识。无效及触及通道高辐亮度端点的辅助值置零，主网络的共同支持域、VIIRS 阳性及天气背景保持一致。原有输入及共享层使用同一初始权重，辅助通道初始权重为零。三套网络重用相同训练切片顺序、随机种子和训练步数。分别用白天和夜间扩样的原登记比较，候选均在同一批校准背景上定阈值。该消融评估所选输入形式的净收益。

| 原候选逐帧告警预算 | 白天告警／同格／一格内，1,578 格 | 夜间告警／同格／一格内，110 格 |
| --- | ---: | ---: |
| 昼夜物理候选 | 2,005／188／366 | 154／15／23 |
| C07、C13 双路 U-Net | 1,993／61／125 | 154／10／18 |
| 双路 U-Net 加 C08 | 2,002／55／95 | 154／14／24 |
| 双路 U-Net 加 C14 | 2,002／41／78 | 154／14／24 |

随机种子 913 的基础网络逐项复现第 38 节的候选和留出结果。按源日 0.1% 晴空背景设定，夜间基础网络、C08、C14 的印度背景越阈率分别为 2.320%、1.946%、0.976%，物理候选为 0.202%。同格命中分别为 34、38、41 和 23 格，实际告警分别为 2,180、1,850、972 和 219 格。白天两种辅助波段增添后的锁阈同格命中为零，相近告警量下两者也少于原双路网络。 [白天消融结果](results/module1/equal_alarm_holdout/weather_supervised_day_auxiliary_bands.json) · [夜间消融结果](results/module1/equal_alarm_holdout/weather_supervised_night_auxiliary_bands.json)

夜间使用两个训练种子在同一训练、校准与印度窗口复算，并加入澳大利亚 03-23 14:30、03-24 15:00 UTC 两个较高观测角窗口。印度的种子 913 逐帧结果得到复现。逐帧相近告警量下，印度 110 个参照格的结果如下。

| 印度夜间同格命中 | 种子 913 | 种子 1777 |
| --- | ---: | ---: |
| 局部热峰 | 15 | 15 |
| 基础双路 U-Net | 10 | 13 |
| U-Net 加 C08 | 14 | 13 |
| U-Net 加 C14 | 14 | 11 |

两帧澳大利亚窗口共 83 个参照格。在现有局部热峰对应的 19 个告警预算下，所有三臂和两个种子的同格及一格内命中均为零。源日 0.5% 设定下，局部热峰在该两窗同格命中 1/83、告警 219 格，扩展 C14 的种子 1777 命中 3/83、告警 2,242 格。印度初试的辅助波段增益没有稳定跨种子、跨区复现。试运行维持 C07 与 C13 主方案，C08/C14 保留为可选研究输入。 [夜间种子与高观测角迁移对照](results/module1/equal_alarm_holdout/weather_supervised_night_auxiliary_transfer.json)

## 40. 高观测角弱火的同格短时辐亮度累积

`module1.temporal_archive_audit` 复用澳大利亚五个已登记夜间窗口，并使用一组印度低观测角窗口作对照。读取目标帧前 60 min 的原生 FY‑4B 观测，预热帧只用于因果评分。对当前中心仍有正辐亮度异常的格，分别比较三帧和五帧同格累积。各帧残差沿用第 23 节 C07 局地辐亮度归一化，至少半数以上为正且每一帧均须有效，才把归一化残差和的正增量加到当帧评分。历史产品须已可用、实际历史行时早于当前行时，间隔固定 15 min。缺帧、当前弱信号不成立或无持续性证据时，采用当帧单格辐亮度分数。

各候选在同一 C13 云代理及有效观测域上，按原局部热峰实际告警数、每百万有效格次 1,300 个告警两种逐帧上限回放。对火点参照分别统计同格和同帧一对一邻格，按照真实行时检查前一小时的 C07 局地温差。背景统计采用第 37 节的天气和点表筛选，只用于告警负担的场景诊断。五个澳大利亚窗口和印度窗曾用于既往比较，属于回顾性试验。

| 每百万有效格次 1,300 个告警 | 澳大利亚 159 格，同格／一格内 | 印度 110 格，同格／一格内 |
| --- | ---: | ---: |
| 局部热峰 | 0／0 | 17／26 |
| 单帧辐亮度 | 2／5 | 17／26 |
| 既有短时累积 | 0／0 | 20／27 |
| 同格三帧辐亮度 | 1／5 | 18／29 |
| 同格五帧辐亮度 | 0／3 | 18／28 |

澳大利亚各方案在五个窗口均为 290 个告警，印度各方案均为 116 个告警。澳大利亚三帧与五帧方案的天气背景告警分别为 281、284 个，单帧辐亮度为 266 个，局部热峰为 206 个，共用 215,555 个背景格次。印度按本轮预热后的局部热峰锁阈预算 155 个告警时，三帧、五帧同格均命中 17 个，单帧辐亮度命中 16 个，局部热峰命中 15 个。

澳大利亚 159 个参照格在五个逐帧时距均有有效 C07 局地温差。当帧和前 15 min 同格达到 2 K 的均为 0 个，前 30、45、60 min 分别有 4、2、4 个。这些计数分别按时距统计，可能含同一格次。对应当帧一格内有 7 个参照达到 2 K。印度 110 个参照的当帧同格与一格内分别为 40、57 个。澳大利亚小样中的同格信号偏弱，三帧累积没有换来稳定的额外检出，也增加了背景告警。试运行保留局部热峰；单帧辐亮度保留作高观测角对照。 [澳大利亚逐帧结果](results/module1/equal_alarm_holdout/temporal_coherence_australia_night.json) · [印度逐帧结果](results/module1/equal_alarm_holdout/temporal_coherence_india_night.json)

## 41. 名义地面足迹与葵花 9 号同场热证据

用 `module1.temporal_archive_audit --footprints` 复现第 40 节的 159 个澳大利亚参照格和 110 个印度参照格。将每格的四个标称扫描角边界反投影到参考椭球，计算地面四边形面积。火强密度使用同平台、同一分钟去重后的 VIIRS 格内总 FRP 除以该面积。该面积用于比较地理尺度，热源高度、实际仪器点扩散函数和地形表面积不在该计算中。 [澳大利亚足迹](results/module1/equal_alarm_holdout/nominal_footprint_australia_night.json) · [印度足迹](results/module1/equal_alarm_holdout/nominal_footprint_india_night.json)

澳大利亚参照格的面积中位数为 8.73 km²，印度为 5.67 km²，相差约 1.54 倍。两批格内 FRP 中位数分别为 1.25 和 3.51 MW，面积归一化后分别为 0.142 和 0.623 MW/km²。在低于 0.5 MW/km² 的档内，澳大利亚和印度同格 C07 温差中位数分别为 0.44 K、0.43 K，样本量分别为 134 和 48 格。在 0.5 至低于 1.5 MW/km² 档内，中位数分别为 0.24 K 和 1.24 K，样本量分别为 23 和 41 格。观测角、火场、区域和火强共同变化，以上为样本内分层对照。

独立热证据由 NOAA 归档的 Himawari‑9 原生分段 B07（3.9 µm）和 B14（11.2 µm）提供。用 HSD 头部的投影、定标与行时标选取最接近 FY 行时的分段。FY 名义足迹与 AHI 原生格中心相交后，比较其 B07 以及 B07−B14 对 AHI 周围晴空背景的温差。另读取同场 AHI 云掩膜，统计其标定晴空、可能晴空与云格覆盖。此处比较的是两套原始观测的热信号。 [JMA HSD 格式说明](https://www.data.jma.go.jp/mscweb/en/himawari89/space_segment/hsd_sample/HS_D_users_guide_en_v13.pdf) · [NOAA 葵花数据归档](https://registry.opendata.aws/noaa-himawari/)

5 个澳大利亚窗口的 159 个参照格次均取得葵花 9 号同场数据。实际行时差绝对值最大 205.6 s。每个 FY 足迹内有 1–3 个 AHI 标称像元中心，用至少 41 个外围晴空像元估计 AHI 背景。155 个足迹内所有 AHI 像元均判晴空，其中 27 个足迹里的 B07 最大正异常达到 2 K。FY 当帧的 159 个同格 C07 局地温差均小于 2 K，允许一格后有 7 个达到 2 K。AHI 可辨的热异常与两星名义观测足迹、光谱响应、分钟级时差及实际热源位置共同相关。对澳大利亚这组样本，算法评价需同时保留 FY 同格、邻格、地面格面积和格内参考 FRP 分层。 [Himawari‑9 逐格复算记录](results/module1/equal_alarm_holdout/ahi_australia_footprint_night.json)

## 42. 历史不足时的判火回退门槛

`module1.negative_support --history-fallback-references` 在同一因果回放上比较四种规则门槛。候选在有效历史少于 3 天或 5 天，或时序偏差缺失时触发回退，回退时将 C07 空间阈值再提高 1.5 K 或 3 K。四组共用原规则产生的历史告警反馈、温度、陆地支持域和 C13 云代理。用 VIIRS 标称及高置信植被火点作同格及一对一邻格参考，晴空背景继续采用同期 VIIRS 和 MODIS 点表排除及其一格缓冲。另列出恰有 3–4 天有效历史且时序偏差有值的格次，检验切换分支的作用。

按默认的 10 天回看，中南半岛、印度、苏门答腊共 16 帧，涵盖 475,375 个晴空无记录火背景格次和 224 个参照格次。四组逐格告警完全一致，合计 515 个告警，其中背景告警 452 个，同格命中 25 个，一格内命中 40 个。这批格次没有落入 3–4 天有效历史组。 [中南半岛](results/module1/equal_alarm_holdout/history_fallback_indochina_20260320_day.json) · [印度](results/module1/equal_alarm_holdout/history_fallback_india_20260325_night.json) · [苏门答腊](results/module1/equal_alarm_holdout/history_fallback_sumatra_20260324_night.json)

再以 `--history-days 4` 模拟短档案，使用原来的中南半岛白天和印度夜间各两帧。恰有 3–4 天历史的组分别有 87 和 69 个参照格。表中每格依次给出同格命中、一格内命中和晴空背景告警。两区背景分母分别为 83,009 和 45,414，参照分母分别为 89 和 110。

| 回退条件与空间阈值增量 | 中南半岛白天 | 印度夜间 |
| --- | ---: | ---: |
| 少于 3 天，+3 K | 14／30／143 | 9／12／9 |
| 少于 3 天，+1.5 K | 14／30／143 | 10／14／13 |
| 少于 5 天，+3 K | 10／20／69 | 8／11／15 |
| 少于 5 天，+1.5 K | 10／24／139 | 10／14／23 |

四天情景中，同用 3 K 回退增量时，提高历史要求至 5 天使中南半岛少命中 4 个同格参照，印度背景告警从 9 个增至 15 个。另用两天档案使所有格走回退，放宽空间收紧量使白天背景告警由 69 增至 139 个，同格仍命中 10 个。夜间背景告警由 15 增至 23 个，同格命中由 8 增至 10 个。此轮证据支持现有的 3 天历史要求与 3 K 回退增量。压力试验反映短档案及共享证据条件下的判定差异。正式 FHS 对照应记录实际可用的官方 CLM 历史天数。 [白天四天档案](results/module1/equal_alarm_holdout/history_fallback_indochina_20260320_day_4day_lookback.json) · [夜间四天档案](results/module1/equal_alarm_holdout/history_fallback_india_20260325_night_4day_lookback.json) · [白天两天档案](results/module1/equal_alarm_holdout/history_fallback_indochina_20260320_day_2day_lookback.json) · [夜间两天档案](results/module1/equal_alarm_holdout/history_fallback_india_20260325_night_2day_lookback.json)

## 43. 双路 U-Net 的损失函数消融

`module1.supervised --loss-ablations --repeat-seed 1777` 复用第 38 节的原生双路输入、训练切片及昼夜独立划分。每个种子内六组共用同一初始化和切片序列，均训练 200 步。基线的 Focal γ 为 2，难背景权重为 2。每次只改一项，分别测试 γ=1.5、γ=3、难背景权重 1 或 4，以及在基线上叠加 0.25 倍的 Tversky 损失。Tversky 只在含阳性的切片计算，假阳性权重 0.3、漏检权重 0.7，未知格屏蔽于全部损失。阈值使用源日背景确定，并报告与物理候选同等逐帧告警量的留出对照。

两个种子使用相同的留出窗口。白天有 1,578 个参照格次，物理规则在 2,005 个告警格次下比较，网络各组有 1,992–2,002 个告警格次。印度夜间有 110 个参照格次，各组有 153–154 个告警格次。表中数值为同格命中／一格内一对一命中。

| 方法 | 白天 913 | 白天 1777 | 夜间 913 | 夜间 1777 |
| --- | ---: | ---: | ---: | ---: |
| 昼夜物理候选 | 188／366 | 188／366 | 15／23 | 15／23 |
| 基础 Focal | 61／125 | 34／90 | 10／18 | 13／24 |
| γ=1.5 | 47／86 | 52／119 | 14／21 | 15／22 |
| γ=3 | 37／68 | 26／82 | 13／24 | 11／20 |
| 难背景权重 1 | 63／112 | 35／87 | 5／6 | 15／21 |
| 难背景权重 4 | 55／96 | 39／96 | 16／26 | 2／7 |
| Focal + Tversky | 53／115 | 38／99 | 12／21 | 12／18 |

白天各组网络的同格命中均低于物理规则，种子 913 表现最好的网络命中 63 个同格参照，种子 1777 最好为 52 个。夜间 γ=1.5 在两个种子均增加了同格命中。源日按 0.1% 背景告警率定阈后，目标区晴空背景告警率为 0.743% 和 1.738%，局部热峰为 0.202%。夜间难背景权重 4 的同格命中从 16 个变为 2 个，两个种子的波动大。夜间留出集中在 3 月 25 日。当前证据支持白天使用物理规则余量，夜间使用局部热峰，作为原生试运行方案。 [白天两种子复算](results/module1/equal_alarm_holdout/weather_supervised_day_loss_ablations.json) · [夜间两种子复算](results/module1/equal_alarm_holdout/weather_supervised_night_loss_ablations.json)

## 44. 双路 U-Net 的昼夜权重共享

`module1.supervised --day-night-design DAY_RECEIPT NIGHT_RECEIPT --repeat-seed 1777` 读取第 43 节两份实际回放清单，核对数据校验值及联合切分后从原生 FY‑4B 观测重新构建样本。各使用固定的 Focal γ=2 和难背景权重 2，并保留 SZA 特征。同一随机种子下两套独立权重各训练 200 步，共享模型使用同一初始化交替读入两条完全相同的切片流，共训练 400 步。分别在 3 月 19 日白天与夜间的晴空背景上锁定 0.1%、0.5%、1.0% 工作点，并另作逐帧同告警量诊断。

昼夜训练分别有 553 和 82 个阳性格次。联合训练至校准、校准至留出的最短时间间隔分别为 59.5 与 59 小时。训练窗口与留出窗口在空间上分开。夜间校准与白天留出的窗口相同，3 月 1 日的一块夜间训练窗也与白天校准窗有重叠。因此本轮报告按日期留出的迁移结果。夜间留出来自印度中部 3 月 25 日一个日期，正例和背景标签仍采用第 37–38 节的天气与目录口径。

| 相近的逐帧告警量 | 白天 913 | 白天 1777 | 夜间 913 | 夜间 1777 |
| --- | ---: | ---: | ---: | ---: |
| 昼夜物理方案 | 188／366 | 188／366 | 15／23 | 15／23 |
| 独立权重 | 44／117 | 27／75 | 16／24 | 9／21 |
| 共享权重 | 52／125 | 61／149 | 11／22 | 12／19 |

表内为同格命中和一格内一对一命中。白天以 1,578 个参照格次为分母，实际告警 1,995–2,005 个。夜间以 110 个参照格次为分母，实际告警 153–154 个。共享权重在两个白天留出日、两个种子的同格命中都高于独立训练。夜间的同格变化随种子方向不同，一格内命中在两个种子均少 2 个。按 0.1% 夜间源日背景告警率定阈时，共享权重在目标区的背景告警率为 3.150% 和 0.201%，局部热峰为 0.202%。本轮继续把白天物理规则和夜间局部热峰作为试运行首选。两个阶段的原物理结果及原输入窗口已逐项复核。 [昼夜共享权重复算](results/module1/equal_alarm_holdout/weather_supervised_diurnal_weights.json)

## 45. 双路 U-Net 的编码深度、宽度与跨尺度融合

`module1.supervised --architecture-ablations --repeat-seed 1777` 复用第 43 节的原生样本、Focal γ=2、难背景权重 2 和每个种子 200 步。各臂每次只改变一个结构设置，共用相同切片序列，共有的同形状参数从同一初始张量加载。两级版在 4 km 融合，四级版保留 4 km 与 8 km 融合并在细支路增加 16 km 层。半宽和双宽同时调整细、粗支路。直接拼接使用同一投影层。FiLM 使用由粗支路预测的逐格仿射调制，初始状态为恒等映射。各组输出仍在原生 2 km 网格。历史默认构造与权重键名经过兼容性检查。

RTX 3060 Ti 上另用单批 240 × 240 细格与配对 120 × 120 粗格测量前向推理。FP16 自动混合精度下按正反两次顺序运行，每轮预热 8 次后记录 20 次 GPU 用时中位数。表中显存是相对预热后模型与输入占用的额外峰值。用时包括模型前向计算，数据加载和前处理另计。

| 结构 | 参数量 | GPU 用时，ms | 额外显存，MiB |
| --- | ---: | ---: | ---: |
| 三级门控基线 | 815,681 | 7.73–9.48 | 67.66 |
| 两级 | 180,385 | 4.99–5.06 | 62.21 |
| 四级 | 1,849,409 | 9.95–10.48 | 69.37 |
| 半宽 | 205,921 | 7.36–8.15 | 33.96 |
| 双宽 | 3,246,721 | 15.10–15.36 | 134.15 |
| 直接拼接 | 807,809 | 8.22–8.61 | 67.59 |
| FiLM | 823,553 | 8.67–8.79 | 67.66 |

| 相近逐帧告警量 | 白天 913 | 白天 1777 | 夜间 913 | 夜间 1777 |
| --- | ---: | ---: | ---: | ---: |
| 昼夜物理候选 | 188／366 | 188／366 | 15／23 | 15／23 |
| 三级门控基线 | 61／125 | 34／90 | 10／18 | 13／24 |
| 两级 | 47／96 | 19／43 | 10／21 | 12／20 |
| 四级 | 49／97 | 5／8 | 16／24 | 14／26 |
| 半宽 | 33／88 | 56／152 | 11／22 | 14／23 |
| 双宽 | 35／95 | 9／29 | 11／25 | 14／25 |
| 直接拼接 | 55／126 | 33／71 | 16／25 | 12／16 |
| FiLM | 28／57 | 34／72 | 13／22 | 18／26 |

表中为同格和一格内一对一命中，白天 1,578 个参照格次、1,992–2,005 个告警，夜间 110 个参照格次、153–154 个告警。原物理候选和两个种子的原三级基线逐项复现。白天模型最高同格命中为 61 格，物理候选命中 188 格。夜间四级模型在两个种子的同格和邻格命中均高于同种子的三级基线。按源日 0.1% 背景告警率定阈后，四级模型在留出区分别报 454 和 576 个背景格次，约为 0.500% 和 0.635%，局部热峰报 183 个，约为 0.202%。FiLM 的 18 个同格命中出现在一个种子，相应的源日 0.1% 阈值在留出区告警 2,139 个背景格次。当前证据支持以物理规则和局部热峰继续试运行。 [白天结构消融](results/module1/equal_alarm_holdout/weather_supervised_day_architecture_ablations.json) · [夜间结构消融](results/module1/equal_alarm_holdout/weather_supervised_night_architecture_ablations.json)

## 46. 火点邻格标签与训练切片

`module1.supervised --training-data-ablations --repeat-seed 1777` 在第 43 节昼夜样本及原 Focal 损失上比较六组训练方案。基线在已匹配正例的一格邻域标 `Unknown`，另外分别把可用邻格作为权重 1 和 0.25 的背景标签。可用邻格须通过天气、陆地及质量筛选，且须位于有同期目录中心的匹配正例邻域。若邻格也在其他同期火点的缓冲圈内，就继续屏蔽。任何原正例均保留。三组使用相同的训练切片和中心抽样池，校准与留出也使用同一套标签。

切片消融比较 64 × 64 与 128 × 128 的细格及配对粗格，保持每个种子 200 步，并记录正例、原背景和可用邻格在抽样里的出现次数。改变难背景比例时，含火切片比例固定 50%，难背景与普通背景配对为 20%／30%、30%／20% 或 40%／10%。选择大切片时，每次更新实际看到的像元更多，因此固定步数对照包含空间范围和像元暴露量的共同变化。

| 相近逐帧告警量 | 白天 913 | 白天 1777 | 夜间 913 | 夜间 1777 |
| --- | ---: | ---: | ---: | ---: |
| 昼夜物理候选 | 188／366 | 188／366 | 15／23 | 15／23 |
| 64 格基线，邻格未知，难背景 30% | 61／125 | 34／90 | 10／18 | 13／24 |
| 邻格全权重背景 | 53／102 | 32／91 | 14／24 | 14／25 |
| 邻格 0.25 权重背景 | 61／120 | 33／88 | 13／24 | 14／25 |
| 128 格切片 | 36／88 | 24／61 | 13／23 | 15／26 |
| 难背景 20% | 49／108 | 26／68 | 16／26 | 6／11 |
| 难背景 40% | 52／102 | 28／75 | 13／24 | 16／26 |

表内为同格与一格内一对一命中。白天分母 1,578，实际告警 1,991–2,005。夜间分母 110，实际告警 153–154。昼夜物理方案及两个原网络种子的结果均逐项复现。夜间邻格全权重使两次同格命中分别增加 4 和 1 个。该方案以 0.1% 的源日背景告警率定阈后，留出区背景告警为 311/90,722 和 1,110/90,722，局部热峰为 183/90,722。128 格方案在白天两个种子的同格命中均下降，在夜间均增加。难背景 20% 的夜间命中对训练种子敏感。当前试运行优先采用白天物理规则和夜间局部热峰。 [白天训练数据消融](results/module1/equal_alarm_holdout/weather_supervised_day_training_data_ablations.json) · [夜间训练数据消融](results/module1/equal_alarm_holdout/weather_supervised_night_training_data_ablations.json)

## 47. C13 判别门槛与空间 MAD 上限

`module1.supervised --rule-evidence-design DAY_RECEIPT NIGHT_RECEIPT` 在同一因果回放上计算候选分数。各组共用云和质量筛选、既有告警反馈、历史背景与参照样本。先比较仅 C07 空间余量和加入因果历史的分数，再比较正式候选的 C13 用法。无 C13 判别组去掉评分中的 4 km 光谱项，保留共同的云筛选。硬门槛组以现有绝对高温分支的 4 km 温差条件为前置门槛，白天温差须大于 15 K，夜间须大于 8 K。MAD 对照只调整空间门槛上限，测试无上限及 4、6、7、8 K。7 K 为当前默认值。

各分数分别在 03-19 昼夜校准窗口按 0.1%、0.5%、1.0% 的天气背景告警率锁阈。留出使用白天两个中南半岛日期、印度夜间四帧和澳大利亚夜间两帧。按 45° 分层报告实际告警、参照数和同格命中，一格内命中按同帧一对一计算。另用 `module1.control_calibration --include-rule-evidence --detector-window-size 180` 对照 03-10 和 03-21 的独立 VIIRS 晴空陆地中心样本，检查两日期间的阈值迁移。此处的云代理、目录背景或中心覆盖约束与第 33、37 节一致。

| 按现有方案的逐帧告警预算 | 白天告警／同格／一格内 | 夜间告警／同格／一格内 |
| --- | ---: | ---: |
| 现有昼夜方案，MAD 7 K | 2,005／188／366 | 173／15／23 |
| 仅局部空间异常 | 2,000／168／338 | 172／14／22 |
| 空间加历史，历史不足时回退 | 2,005／188／366 | 173／13／17 |
| 无 C13 判别项，保留云筛选 | 2,005／188／366 | 173／16／23 |
| 加 C13 硬温差前置门槛 | 2,004／144／295 | 154／6／10 |
| MAD 无上限 | 2,005／189／367 | 173／15／23 |
| MAD 4 K | 2,003／184／379 | 173／15／23 |
| MAD 6 K | 2,003／184／379 | 173／15／23 |
| MAD 8 K | 2,005／190／370 | 173／15／23 |

白天参照 1,578 格、背景 330,538 格。夜间参照 193 格、背景 174,282 格，其中澳大利亚高观测角有 83 个参照。各组在相近告警量下均未同格命中这 83 个参照。白天加入历史证据后，同格命中由 168 增至 188。去掉 C13 判别项后的白天命中数与现有规则相同，夜间多 1 个同格命中。硬门槛只让白天 788/1,578、夜间 6/193 个参考格进入排序。夜间源日天气背景上无有限硬门槛分数，锁阈后留出告警为零，应按筛选过严解释。白天 4 K 和 6 K 两组受相同的 6 K 空间门槛下限约束。 [共同天气背景回放](results/module1/equal_alarm_holdout/weather_rule_physical_evidence_ablations.json)

用 03-10 的 3,376 个高观测角条件控制格按 0.1% 定阈后，03-21 的 413 个控制格中，局部热峰在 MAD 7 K 和 4 K 下分别告警 20 和 38 个，去掉 C13 判别项后为 17 个。反向迁移中这三种方案均报 0/3,376。该差异反映两批高观测角控制样本间的阈值漂移。现有 7 K 上限和宽松光谱证据保留为试运行配置，正式工作点依赖独立同场 FHS/CLM。 [独立条件控制迁移](results/module1/equal_alarm_holdout/night_conditional_rule_evidence_transfer.json)

## 48. 全局、昼夜与观测角分层工作点

`module1.supervised --workpoint-design DAY_RECEIPT NIGHT_RECEIPT` 固定白天物理规则和夜间局部热峰的分数，在同一套晴空无记录火背景上分别求一个全局阈值、两个昼夜阈值，以及按昼夜再以 VZA 45° 为界的四个阈值。全局对照对两种物理分数的现有数值尺度使用同一个阈值。三个目标背景告警率为 0.1%、0.5% 和 1.0%。阈值只由源组确定，目标组使用锁定数值。每种做法保持相同的火点参照、背景及有效观测范围。

在第 47 节窗口基础上，`--workpoint-panel` 从已登记窗口补充东北白天 03-14、03-19 的校准和 03-24 的留出，澳大利亚夜间 03-11、03-19 的校准，以及东北、华北夜间 03-24、03-25 的留出。校准结束至最早留出有 59 小时间隔。这批逐日回放用于开发期阈值迁移诊断，采用共同 C13 云代理和天气目录背景。输入清单及各次回放窗口记录在结果内。 [白天窗口登记](results/module1/equal_alarm_holdout/view_angle_day_202603.json) · [夜间窗口登记](results/module1/equal_alarm_holdout/view_angle_night_202603.json) · [澳大利亚窗口登记](results/module1/equal_alarm_holdout/view_angle_night_australia_202603.json)

四个校准组的背景格次为白天 `<45°` 128,203、白天 `≥45°` 63,239、夜间 `<45°` 214,107、夜间 `≥45°` 65,017，共 470,566 个。四个留出组的参照格次分别为 1,578、4,216、110、197，背景格次分别为 330,538、72,523、90,722、99,244。完整回放覆盖 40 帧，原有窗口原配置逐帧结果已复现。白天较大角校准和留出共享东北地区窗口，夜间较大角组比较了澳大利亚和中国北方。角度、区域和背景在这组样本中同时变化。

| 源日 0.5% 工作点 | 白天低角 | 白天高角 | 夜间低角 | 夜间高角 | 共计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全局阈值 | 154／865 | 327／580 | 25／277 | 10／187 | 516／1,909 |
| 昼夜分开 | 154／846 | 326／577 | 25／277 | 10／188 | 515／1,888 |
| 昼夜再按 45° 分层 | 167／1,040 | 261／464 | 25／366 | 6／46 | 459／1,916 |

表内为同格命中与天气背景告警数。三个方案在校准组分别报 2,352、2,351、2,345 个背景格。在目标组，额外角度分层把部分告警从高角转移至低角，合计同格命中减少 56 个，背景告警增加 28 个。源日 0.1% 工作点下，昼夜分开和再分角度分别得到 202／490、205／541。按 45° 两分可限制本次高角场景的告警负担，实际迁移存在检出和告警的互换。试运行继续沿用已记录的昼夜工作点。正式角度阈值还需同期官方 CLM、业务 FHS 及按观测条件覆盖的背景样本。 [固定阈值迁移与逐帧结果](results/module1/equal_alarm_holdout/weather_rule_workpoint_policies.json)

## 49. 历史回看长度与当日天气校正

`module1.supervised --causal-history-design DAY_RECEIPT NIGHT_RECEIPT` 复用第 47 节的校准和留出窗口，比较 7、10、15 天回看以及 10 天回看关闭逐像元天气校正。各组从 L1 起重新生成历史背景、温偏和评分，并在各自窗口内应用当时已生成的告警反馈。云代理、地理支持域和正负样本规则固定。各组在相同校准样本上以 0.1%、0.5%、1.0% 天气背景告警率定阈，后续留出窗口只应用已定阈值。另报告试运行固定阈值、每组内的逐帧同告警量对照及至少三天历史的格次计数。

| 源日 0.5% 工作点 | 白天同格／一格内／背景告警 | 夜间同格／一格内／背景告警 |
| --- | ---: | ---: |
| 10 天／逐像元 | 167／332／1,040 | 26／42／583 |
| 7 天／逐像元 | 163／334／1,078 | 26／43／714 |
| 15 天／逐像元 | 167／336／992 | 25／39／556 |
| 10 天／关闭天气校正 | 158／317／1,041 | 39／60／840 |

每组回放 22 帧，白天留出 1,578 个参照和 330,538 个天气背景格，夜间 193 个参照和 174,282 个天气背景格。10 天逐像元基线逐项复现第 47 节。7 天回看使夜间 2,096 个有效格次失去至少三天的历史支持。15 天回看在 0.5% 源日工作点下，与 10 天方案的白天同格命中相同、夜间少 1 个，背景告警分别少 48 和 27 个。关闭校正后的同格增加集中在夜间，伴随 257 个额外背景告警。当前试运行继续使用 10 天与逐像元校正，15 天进入同场产品复核的备选范围。 [跨区域因果回放](results/module1/equal_alarm_holdout/weather_rule_causal_history_sensitivity.json)

`module1.rule --weather-correction same_land --landcover PATH` 提供同地类邻域温偏。温偏原始样本仍来自当前扫描之前的合格观测。先用同类 11×11 环窗，样本不足时扩至 15×15，两圈均不足时使用原逐像元温偏。局地同类检验使用已有 WorldCover 地类，逐像元、同类邻域和关闭校正共用相同地类屏蔽。 [旧地类输入核验](results/module1/equal_alarm_holdout/worldcover_and_clm_ingestion_march21.json)

伊朗局地窗口用一幅既有 WorldCover 2021 v200 瓦片生成 6,416 个有主导地类的原生格。按真实行时和地类覆盖，在登记的各候选过境小时内优先取配对参照最多的实际 L1 扫描。白天和夜间校准分别为 03-18 10:00、03-13 22:45 UTC，留出分别为 03-21 10:45、03-20 22:15 UTC。留出分别有 5 和 7 个参照格、4,493 和 2,435 个天气背景格。下表给出各自在源日按 0.5% 定阈后的同格命中、一格内一对一命中和天气背景告警。

| 伊朗 10 天回看 | 白天 | 夜间 |
| --- | ---: | ---: |
| 逐像元校正 | 0／0／12 | 0／3／34 |
| 关闭校正 | 0／0／0 | 0／2／8 |
| 同地类邻域校正 | 0／1／16 | 0／3／47 |

同类邻域平滑改变了温偏分布，夜间留出温偏第 95 百分位由 1.60 K 降到 1.05 K。夜间两种校正的邻格命中相同，邻域校正多报 13 个背景格。这项比较的参照集中于单个地类瓦片和两个留出时次。 [原生回放与地类覆盖](results/module1/equal_alarm_holdout/worldcover_iran_weather_correction_sensitivity.json)

## 50. 双路 U-Net 的因果热异常序列

`module1.supervised --temporal-ablations --repeat-seed 1777` 比较原 15／30 分钟亮温差分、用 4 帧热异常替换差分、在保留差分的同时添加 4 帧热异常。每帧使用前 15、30、45、60 分钟原生 C07 相对其当时局地背景的亮温余量。前帧须与当前格同昼夜，实际行观测已结束，且产品在当前可用时刻之前已到。缺测的历史格使用零值和独立的有效掩膜，保留真实零余量。新增 4 个残差量和 4 个掩膜通道的初始卷积权重为零，兼容权重与原网络一致。训练切片、步骤、损失和校准方法固定。替换组将旧差分通道置零，追加组保留它们。

白天沿用第 43 节样本，夜间沿用包含澳大利亚高观测角留出的第 39 节样本。每个组的先前帧有效支持分别对正例、背景和全部原生有效格计数。本轮比较仍以同格、同帧一对一邻格和背景告警为主，事件首报延迟通过后续连续事件评估检验。

夜间留出的 193 个参照格次四帧均有有效余量，其中澳大利亚高观测角组有 83 个。在约 173 个逐帧约束告警下，所有网络变体在这 83 个格次中同格和一格内命中均为零。印度夜间的两次训练中，以四帧余量替换差分的同格命中为 0 和 16 个，追加四帧余量为 14 和 9 个，原网络为 10 和 13 个。原物理局部热峰同格命中 15 个。 [夜间四帧输入与有效支持](results/module1/equal_alarm_holdout/weather_supervised_night_temporal_ablation.json)

| 相近逐帧告警量 | 白天 913 | 白天 1777 | 夜间 913 | 夜间 1777 |
| --- | ---: | ---: | ---: | ---: |
| 昼夜物理候选 | 188／366 | 188／366 | 15／23 | 15／23 |
| 原 15／30 分钟差分 | 61／125 | 34／90 | 10／18 | 13／24 |
| 四帧余量替换差分 | 82／183 | 71／159 | 0／0 | 16／25 |
| 保留差分，追加四帧余量 | 60／131 | 70／166 | 14／25 | 9／19 |

表内为同格与一格内一对一命中，白天分母为 1,578，告警 1,992–2,005 个。夜间分母为 193，告警 171–173 个。物理方案和两种子原网络在相同窗口上逐项复现。白天替换方案在两种子都提高同格和一格内命中，最高同格为 82，物理候选为 188。夜间留出 60 分钟背景余量可用率约 99.5%，校准期约 39.8%。源日 0.1% 阈值应用到夜间留出后，替换组报 1,938 和 3,688 个背景告警，物理候选报 242 个。试运行仍使用原物理候选。 [白天四帧输入结果](results/module1/equal_alarm_holdout/weather_supervised_day_temporal_ablation.json)

## 51. 低分候选两帧确认与事件首报

`module1.supervised --weak-confirmation-design DAY_RECEIPT NIGHT_RECEIPT` 复用第 48 节的高、低观测角窗口。校准期分别按昼夜计算 0.1% 高分阈值与 0.5% 低分阈值。三种方式均锁定阈值后回放，分别为高分单帧发布、低分以上单帧发布，以及高分直接发布并仅对低分区间做两帧确认。两帧方案要求前一个名义 15 分钟扫描的一格邻域有超过低分阈值的同昼夜证据。前帧产品须已可用，且使用的行已在当前行观测开始前结束。没有合格前帧时，低分格等待，已满足高分条件的格照常发布。每个评估窗口单独预读一帧，先前帧只作为可用证据及因果回放预热。

`module1.registered_event_replay --registered-watches PATH --weak-confirmation-report PATH` 读取第 26 节 03-21 的原登记事件和对应 VIIRS 判火、定位文件。注册时判定已观测的事件格作为固定空间坐标。观察窗口覆盖注册名义时刻前 15 分钟至后 30 分钟的四个时次，额外预读前 30 分钟。主试验锁定的夜间阈值用于这些窗口。事件结果以产品可用 UTC 的最早告警为首报，分别在同格和一格内统计相对单帧低分发布的延迟和丢失。最早登记与最后校准相隔 48 小时。首报指标描述这段窗口内的卫星告警时序。

校准背景共 470,566 个格次。白天高分及低分阈值为 3.510 和 −0.770，夜间为 0.839 和 −0.818。校准组高分单帧背景告警分别为 191/191,442 和 279/279,124，低分单帧分别为 956/191,442 和 1,395/279,124。留出组白天有 5,794 个参考格次和 403,061 个天气背景格次，夜间为 307 和 189,966。留出参照中，白天 5,789/5,794 与夜间 295/307 有合格前帧评分。

| 留出发布方式 | 白天同格／一格内命中 | 白天背景告警 | 夜间同格／一格内命中 | 夜间背景告警 |
| --- | ---: | ---: | ---: | ---: |
| 高分单帧 | 178／292 | 330（0.082%） | 21／35 | 146（0.077%） |
| 低分单帧 | 485／791 | 1,410（0.350%） | 35／69 | 465（0.245%） |
| 仅低分两帧确认 | 398／633 | 928（0.230%） | 30／57 | 309（0.163%） |

相对于低分单帧，两帧确认减少白天 482 个与夜间 156 个天气背景告警，同时同格命中分别少 87 与 5 个。一格内命中分别少 158 与 12 个。夜间 VZA ≥45° 时，两帧方案为 6/197 同格命中，低分单帧为 10/197，高分单帧为 6/197。该组背景告警分别为 87、188、30 个。上述百分比均按天气及火点目录筛选后的背景格次计算，使用 C13 云代理。 [留出工作点、前帧覆盖与逐帧结果](results/module1/equal_alarm_holdout/weather_rule_weak_confirmation.json)

独立首报回放覆盖六个窗口的 17 个登记事件，其中 13 个在登记扫描有可评价的夜间参照锚点。低分单帧在窗口内同格报出 3 个事件。两帧确认保留 3 个，2 个首报时间相同，1 个推迟 886 秒，约 14 分 46 秒。一格内口径下，低分单帧报出 7 个事件，两帧确认有 4 个保持相同首报，另 3 个在观察窗内未报。两帧方案减少了背景告警，也滤掉部分短时出现的弱热信号。试运行维持白天物理规则和夜间局部热峰的单帧发布。首报结果限于本批夜间窗口及产品可用时刻。 [独立登记事件回放](results/module1/equal_alarm_holdout/registered_event_weak_confirmation_latency.json)

## 52. 夜间 C07 地面足迹补偿

`module1.supervised --night-footprint-design NIGHT_RECEIPT` 复用第 48 节夜间样例，以标称四角反投影计算各原生格地面面积。试验把正的局地 C07 亮温异常按地面面积与 4 km² 的比值放大，比例下限为 1，面积缺失时取 1。夜间局部热峰中的空间余量加入这部分增量，原绝对高温判据、历史项和 4 km 光谱项保持原设定。两个评分复用同一观测筛选和真实行时。

校准含中南半岛及澳大利亚 7 帧、279,124 个天气背景格次。留出含印度、澳大利亚及华北 10 帧、307 个 VIIRS 参考格次和 189,966 个背景格次。校准期分别按 0.1% 与 0.5% 背景告警率锁阈。另用每帧原候选的总告警数约束补偿评分，用于评价排序。

| 夜间留出工作点 | 原局部热峰同格／一格内／背景告警 | 补偿评分同格／一格内／背景告警 |
| --- | ---: | ---: |
| 源日 0.1% 锁阈 | 21／35／145 | 14／29／97 |
| 源日 0.5% 锁阈 | 35／69／465 | 36／71／698 |
| 逐帧等总告警量，合计各 202 个 | 21／38／162 | 22／40／161 |

0.5% 工作点的高观测角组同格从 10/197 增至 13/197，背景告警从 188 增至 472。逐帧等告警量下，高角同格都为 6/197，新增的一个同格命中来自低角组。两档锁定工作点下，补偿均未同时提高检出并控制背景告警。试运行继续使用局部热峰。上述开发场景使用 C13 云代理，独立 FHS 对照样例未读取辐射和产品结果。 [面积补偿、阈值迁移及逐帧结果](results/module1/equal_alarm_holdout/weather_night_footprint_compensation.json)
