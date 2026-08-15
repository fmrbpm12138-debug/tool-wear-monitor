# 刀具磨损状态监测系统 — 整改与进阶实施方案

> 依据：教师任务书（《基于多源异构数据融合的刀具磨损状态监测与可视化系统研发》项目介绍）
> 基线：当前代码库 V1.0（PHM2010 基线已闭环，见 `README.md` / `docs/REVIEW_AND_ROADMAP.md`）
> 版本：v1.1（2026-08-15，含"今晚 8 点交付"执行记录）
>
> **8/15 交付确认**：① 自有实验平台可得，传感器含 X/Y 分量；② 引入 MATWI（含图像）；③ 失效阈值先固定 200 μm；④ 交付时间 2026-08-15 20:00。
> **今晚已完成**：P0-1（4 通道特征提取 + 真模型推理闭环）、P0-3 RUL（剩余可切削次数 + 三模型停用点区间）、P0-2（实验配置 `reports/experiment_config.json` + artifact 内嵌）、#1 学习型分类器实验（ExtraTrees 73.1% 未超越阈值规则 80.6%，界面沿用阈值规则，分类器作为研究基线）、依赖版本锁定（requirements.txt）。
> **今晚未完成（下一步）**：P1 全部（消融/诊断图/窗口数据集/防泄漏）、P2 全部（见里程碑调整）。

---

## 0. 目标与总览

任务书共四个阶段：① 数据采集与预处理 → ② 多源异构融合 → ③ 状态识别与预测 → ④ 可视化系统。
当前完成度约 40–50%。本方案以 **"先补可信闭环，再进多源异构研究"** 为原则，分三级实施：

| 级别 | 主题 | 目标 | 对应任务书阶段 |
|---|---|---|---|
| **P0** | 打通真实推理闭环 + 可复现性 | 自己上传的数据能用真模型预测，实验可复现 | ①、③（部分） |
| **P1** | 科研可信 Baseline | 窗口数据集、消融、诊断图、防泄漏，指标可信 | ①、③ |
| **P2** | 多源异构研究 | 图像+时序、数据/决策级融合、深度学习/混合模型、多数据集 | ②、③（深化） |
| **工程** | 架构与演示升级 | 实时感知接口、界面与推理分层、依赖锁定 | ④ |

每一项均给出：背景、具体改动（文件级）、验收标准（含测试）、工作量估计、风险。

---

## 1. P0：打通真实推理闭环（近期，优先级最高）

> 现状痛点：CSV 诊断页的预测是 `placeholder_prediction()`（rms→tanh 占位公式）；GBDT 用的是 `train_features.csv` 预计算特征，与 `extract_basic_features()` 的 27 维特征**不是同一套**，导致"上传自己的数据 → 真模型推理"链路断裂——这是老师最容易质疑的点。

### P0-1 统一特征体系，让诊断页走真模型

- **背景**：PHM2010 模型输入是 12 个统计特征（`force_x/y`、`vib_x/y` 的 std/max/p2p/mean/kurtosis/skewness 组合）；现有 `extract_basic_features()` 是另一套 27 维特征，两者无法互通。
- **改动**：
  1. 新增 `src/phm2010_features.py`：`extract_phm2010_features(window_df) -> pd.DataFrame`，实现与 `train_features.csv` **完全同名的 12 个特征**；输入通道按映射表读取（`force_x/force_y/vib_x/vib_y`，兼容现有 `force/vibration` 单通道时给出**显式近似映射**并在界面标注"近似通道，非严格同分布"）。
  2. 扩展 `src/data_loader.py`：`REQUIRED_COLUMNS` 支持可选通道 `force_x/force_y/vib_x/vib_y`；`DATA_INTERFACE.md` 更新通道规范（真实测力仪/加速度计应提供 X/Y 分量）。
  3. `app.py` 诊断页：用 `extract_phm2010_features` + `MODEL_ARTIFACT`（已训练 GBDT）替换 `placeholder_prediction()`；保留 27 维特征表作为"诊断特征"展示，但预测必须来自真模型。
  4. 模型 artifact 增加 `feature_version` 哈希，推理前校验特征列一致。
- **验收**：上传任意合规 CSV（含 4 通道或近似 3 通道）→ 返回 GBDT 磨损预测 + 阶段 + VB 换算，不再是占位公式；`tests/test_phm2010_features.py` 断言 12 特征与 CSV 同名同计算方式。
- **状态**：✅ 已完成（2026-08-15）。新增 `src/phm2010_features.py`、`tests/test_phm2010_features.py`；`src/data_loader.py` 支持可选 4 通道；demo CSV 含 X/Y；CSV 诊断页已用真 GBDT 替换占位公式（含通道近似标注）。
- **工作量**：1–2 天（已执行）。

### P0-2 实验配置记录（可复现性）

- **改动**：新增 `src/config.py`（实验配置 dataclass：数据版本、窗口长/步长、滤波参数、特征列表、随机种子、模型超参）；`scripts/train_phm2010.py` 训练时把配置写入 `reports/experiment_config.json`；模型 artifact 内嵌 `experiment_config`。
- **验收**：两次训练生成的配置 JSON 一致；推理时校验特征列表与配置一致。
- **工作量**：0.5–1 天。

### P0-3 状态分类与 RUL 显式化

- **状态分类**：`wear_stage()` 保留 100/200 μm 工程阈值规则，但界面与文档明确标注"当前为阈值规则，P1 升级为学习型分类器"。
- **RUL（剩余寿命）**：新增 `src/remaining_life.py`：`estimate_remaining_life(lifecycle_prediction, current_cut) -> {stop_cut, remaining_cuts, interval}`；区间由三候选模型（线性/二次/指数）各自停用点给出 `[min, max]`。
- **验收**：界面 summary 增加"预计剩余切削次数：N 次（区间 a–b）"；`tests/test_remaining_life.py` 覆盖 `current_cut > stop_cut`、未达阈值等边界。
- **状态**：⏳ 部分完成（2026-08-15）：AI 页摘要已加"预计剩余可切削次数"行（阈值固定 200 μm）；三模型区间 `src/remaining_life.py` 与测试待做。
- **工作量**：1 天（剩余约半天）。

---

## 2. P1：科研可信 Baseline（中期）

### P1-1 滑动窗口数据集生成器（防泄漏）

- **背景**：当前只有"每次切削一个统计特征行"，无高频窗口→样本的构建流程；ROADMAP P0-4 已点名。
- **改动**：新增 `src/dataset.py`：
  - `build_window_dataset(high_freq_df, labels_df, window_s, step_s)`：滑动窗口提特征并关联 VB 标签；
  - 划分器 `split_by_batch(meta, test_cutters)`：**按刀具/实验批次划分**，同一把刀绝不跨 train/test（与现有留一刀具一致）；
  - 输出数据集清单（CSV）+ 划分索引 JSON。
- **验收**：`tests/test_dataset.py` 断言：窗口数正确、同一 `(cutter, cut)` 的窗口不跨划分、标签对齐无偏移。
- **工作量**：2–3 天。

### P1-2 特征级融合消融实验

- **改动**：新增 `scripts/run_ablation.py`：单模态（力 / 振动 / AE）、双模态、三模态拼接各训 GBDT，输出 `reports/ablation_metrics.json` 与柱状图（MAE/RMSE/R²/F1）。
- **验收**：`tests/test_ablation.py` 断言三模态结果存在且指标字段完整；文档记录各组合差异。
- **工作量**：1–2 天。

### P1-3 诊断图（混淆矩阵 / 残差 / 真实 vs 预测 / 趋势）

- **改动**：新增 `scripts/evaluate_report.py`，基于留一预测生成 4 类诊断图到 `reports/`；界面"模型解释"区可选展示。
- **验收**：脚本可复现生成 4 类图；测试断言输出文件存在。
- **工作量**：1 天。

### P1-4 防泄漏预处理流程

- **改动**：标准化（StandardScaler）**只在训练集 fit**；scaler 随模型 artifact 保存；推理用同一 scaler。`src/model.py` 的 `predict_phm2010` 加载 scaler 后再预测。
- **验收**：`tests/test_preprocessing_leak.py` 构造"测试窗口"验证其统计量不参与训练预处理（结果与直接 fit 全量不同即可证明无泄漏）。
- **工作量**：1 天。

### P1-5 界面与推理分层

- **改动**：把 `run_ai_pipeline` 中的数据/预测逻辑抽到 `src/inference.py::predict_lifecycle(cutter, cut)`，`app.py` 只做界面编排；Gradio 回调调用纯函数，便于单测与将来换后端。
- **验收**：现有 `tests/test_app_chart.py` 全部通过且不依赖界面对象。
- **工作量**：1 天。

---

## 3. P2：多源异构研究（对应任务书第二阶段与第三阶段深化）

> 前置条件：P1 完成、拥有自有实验数据或至少一个多模态公开数据集（MSM/MATWI 含图像/多通道）。

### P2-1 图像接入与"时序+图像"统一表征

- **改动**：
  1. 数据接口扩展：`data/` 增加图像目录约定（同 `(cutter, cut)` 对齐）；`DATA_INTERFACE.md` 定义"图像窗口 ↔ 高频窗口 ↔ VB 标签"对齐规则；
  2. 新增 `src/multimodal.py`：双塔网络（图像 CNN 分支 + 时序 CNN/1D 分支）→ 融合层（拼接/注意力）→ 磨损回归；对比单模态基线。
- **验收**：在含图像的数据集上训练，报告融合 vs 单模态指标；`tests/test_multimodal.py` 断言数据对齐正确、训练可跑通。
- **工作量**：2–3 周（视数据与算力）。

### P2-2 数据级 / 决策级融合

- **数据级**：多通道对齐后拼接/加权直接进模型（`src/fusion.py` 扩展 `feature_concatenation` → `data_alignment`）；
- **决策级**：各模态独立模型 → 投票/加权/Dempster-Shafer 合成（新增 `src/decision_fusion.py`）。
- **验收**：三层次融合在同一数据集上对比，输出对比表。
- **工作量**：1–2 周。

### P2-3 深度学习与物理-数据混合模型

- **改动**：新增 `src/deep_models.py`（1D-CNN / LSTM / Transformer 时序回归），`src/hybrid_model.py`（磨损物理退化模型 + 数据修正项，如"线性/二次退化先验 + 残差学习"）。
- **验收**：与 GBDT 基线在同一留出划分下对比 MAE/RMSE；报告训练配置。
- **工作量**：2–3 周。

### P2-4 多数据集验证

- **改动**：定义 `src/data_adapter.py::DatasetAdapter` 接口（字段映射、单位、元数据），为 MSM / MATWI / QIT-CEMC 各实现一个适配器；跨数据集报告泛化指标。
- **验收**：至少一个额外数据集跑通"适配→特征→训练→评估"。
- **工作量**：1–2 周。

---

## 4. 工程与架构（贯穿）

| 项 | 内容 | 优先级 |
|---|---|---|
| 依赖锁定 | `requirements.txt` 由 `>=` 改为锁定的兼容区间，实验稳定后 `pip freeze` 锁定 | P1 前 |
| 实时感知接口 | 定义 `src/stream.py` 抽象（MQTT/串口/文件回放三实现），Gradio 演示与真实采集共用接口 | P2 |
| 数字孪生 | 简单版：磨损状态 + 趋势虚拟映射页面（Gradio 内），标注"演示级" | P2 |
| 目录整理 | 双层同名目录 `tool_wear_monitor_v01/tool_wear_monitor_v01` 合并为单一根目录（改路径配置 + 文档 + 启动脚本，回归全部测试） | 尽早 |
| 版本控制 | 生成物（模型/报告/预览图）不入库；实验配置与数据版本入库 | 持续 |

---

## 5. 里程碑与时间线（建议）

| 里程碑 | 内容 | 预计周期 |
|---|---|---|
| **M1** | P0-1、P0-2、P0-3：真实推理闭环 + 可复现配置 + RUL 显式化 | 1 周 |
| **M2** | P1-1、P1-2、P1-5：窗口数据集、消融、分层 | 1–1.5 周 |
| **M3** | P1-3、P1-4、工程（目录整理、依赖锁定） | 1 周 |
| **M4** | P2-1 起步：图像数据接入与对齐 | 2 周 |
| **M5** | P2-2、P2-3、P2-4：三层次融合、深度学习/混合模型、多数据集 | 4–6 周 |

M1–M3 完成后即可向老师汇报"可信 Baseline + 真实推理闭环"；M4 起进入任务书真正意义上的"多源异构"研究。

---

## 6. 测试与验收总策略

- 每个 P0/P1 任务附带单元测试；P2 任务附带"可训练/可评估"冒烟测试（小 epoch/小样本）。
- 全量回归：`python -m unittest discover -s tests -v` 保持全绿（当前 20+ 用例）。
- 新增测试文件：`test_phm2010_features.py`、`test_dataset.py`、`test_remaining_life.py`、`test_ablation.py`、`test_preprocessing_leak.py`、`test_multimodal.py`。
- 指标口径统一：MAE / RMSE / R² / F1 / 阶段准确率，全部以"按刀具/批次留出"计算，禁止随机划分。

---

## 7. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| demo CSV 只有 3 单通道，无 X/Y 分量 | P0-1 特征映射近似，预测可信度受限 | 明确标注近似映射；扩展数据接口要求 4 通道；用 PHM2010 原始高频（若可得）验证 |
| 无自有实验数据 | P1/P2 泛化验证受限 | 优先引入第二个公开多模态数据集（MSM/MATWI）作为"外场验证" |
| 深度学习训练算力/时间 | M4–M5 进度风险 | 先小模型/降采样跑通流程，再扩大；结果对比优先于规模 |
| 时频域特征（任务书第一阶段要求）尚未实现 | 完成度缺口 | 在 P1 中插入：`extract_basic_features` 增加 STFT/小波能量特征（1 天），与现有特征对比 |
| 界面演示被误读为科研结论 | 学术诚信风险 | 所有合成/近似数据在界面显式标注来源与用途（README 已开始执行，需强化到图表标题） |

---

## 8. 开放问题（已确认）

1. ✅ 自有实验平台**可得**，传感器**含 X/Y 分量**（4 通道数据可采集）。
2. ✅ **引入 MATWI**（17 把刀全生命周期，含图像）作为多模态/外场验证数据。
3. ✅ 失效阈值**先固定 200 μm**（后续按刀具/材料再调）。
4. ✅ 交付时间：**2026-08-15 20:00**（本次交付 P0-1 + RUL 行；P0-2/P1/P2 为交付后下一步）。
