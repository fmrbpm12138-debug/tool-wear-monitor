# 刀具磨损 AI 监测系统 V1.0

## 1. 当前完成状态

系统已经使用 PHM2010 真实刀具磨损数据完成以下闭环：

- 真实数据读取与审计
- 跨刀具训练和验证
- 模型比较与持久化
- 单刀次磨损量与阶段推理
- 全生命周期真实值/预测值趋势
- 剩余寿命（RUL）：剩余可切削次数 + 三模型停用点区间
- 实验配置记录（`reports/experiment_config.json`）
- 模型特征重要性
- Gradio 可视化系统
- 上传自采 CSV → PHM2010 同款特征 → 真模型迁移推理（4 通道优先，3 通道近似映射并标注）

主链路：

`PHM2010真实数据 → 传感器特征 → 留一刀具验证 → 模型选择 → 模型保存 → AI推理 → 可视化`

## 2. 真实数据与验证

- 数据集：PHM2010 CNC 铣削刀具磨损任务。
- 数据规模：`c1/c4/c6` 三把训练刀具，每把 315 次切削，共 945 个真实样本。
- 特征（主口径，2026-08-20 起）：**27 维自算特征**，由 PHM2010 原始高频波形计算（力/振动/声发射三通道各 9 维），构建脚本见 `scripts/build_phm2010_27dim.py`（原始数据放 `data/phm2010/c1,c4,c6`）。
- 标签：每次切削的最大后刀面磨损，单位 μm。
- 验证：留一刀具交叉验证，不把同一把刀随机拆到训练和测试中。
- 防泄漏：`cut` 只用于趋势展示，不作为模型输入。

当前结果（27 维主口径，Gradient Boosting）：MAE `14.88 μm`，RMSE `20.53 μm`，R² `0.750`，阶段准确率 `78.2%`（c1 90.5% / c4 75.2% / c6 68.9%）。

口径对比（同协议留一刀具）：12 维第三方特征 MAE 14.20/阶段 80.6% vs 自算 27 维 MAE 14.88/阶段 78.2% vs 自算 18 维（剔除 AE）MAE 14.71/阶段 80.3%——详见 `reports/compare_12dim_27dim.json`。结论：自算特征与官方特征总体相当（全链路闭环成立），AE 特征对模型无额外增益；自算特征跨刀泛化 c1 更优、c6 偏弱（如实记录）。

磨损阶段研究结论：学习型分类器实验（ExtraTrees 留一验证 71.5%）未超越阈值规则（78.2%），界面沿用阈值规则，分类器保留为研究基线；序数分类（Frank & Hall 分解）73.3% 较扁平分类有微弱提升（详见 `reports/improvements_metrics.json`）。

## 3. 一键运行

当前项目按 Python 3.9 兼容环境维护。请先确认 `python --version` 为 3.9.x；依赖文件已将 Gradio 固定在兼容 Python 3.9 的 4.x，并将 NumPy 限制在 1.x，避免科学计算库二进制不兼容。

Windows：

```bat
run_windows.bat
```

Windows 启动器会自动使用名为 `tool_wear_monitor` 的 Conda 环境，检查依赖、数据和模型，并打开 `http://127.0.0.1:7860`。日常启动不会重复安装依赖或重新训练；只有缺少相应产物时才会自动生成。可用 `run_windows.bat --check` 仅执行启动前自检；`run_windows.bat --test` 运行完整测试套件后退出。

手动运行：

```bash
pip install -r requirements.txt
python scripts/train_phm2010.py
python -m unittest discover -s tests -v
python app.py
```

浏览器访问 Gradio 输出的本地地址。首页是 PHM2010 真实模型监测，第二个标签页保留同步 CSV 波形诊断。

## 4. 原始 CSV 输入格式

一个同步 CSV，至少包含：

- `timestamp`：秒
- `force`：切削力
- `vibration`：振动
- `ae`：声发射

可选：

- `force_x`、`force_y`、`vib_x`、`vib_y`：X/Y 分量（真实测力仪/加速度计双轴输出）。存在时，"原始 CSV 波形诊断"页将按 PHM2010 同款定义提取 12 个特征并用已训练 GBDT 做真模型推理；缺失时使用近似映射并在摘要中明确标注。
- `vb`：后刀面磨损宽度
- `wear_stage`：磨损阶段

内置 `data/demo_multisensor.csv` 只是界面测试用合成数据，不代表真实加工物理过程。

## 5. 关键产物

- `data/phm2010/train_features.csv`：真实特征与磨损标签（12 维第三方口径，历史基线）。
- `data/phm2010/train_features_27dim.csv`：自算 27 维主口径数据集（原始波形构建，脚本 `scripts/build_phm2010_27dim.py`）。
- `data/phm2010/SOURCE.md`：数据来源和约束。
- `models/phm2010_wear_regressor.joblib`：最终模型包。
- `reports/phm2010_metrics.json`：候选模型和逐刀具指标。
- `reports/phm2010_loco_predictions.csv`：跨刀具验证预测。
- `scripts/train_phm2010.py`：一键训练脚本。

## 6. 项目目录

```text
tool_wear_monitor_v01/
├── app.py
├── data/
│   └── demo_multisensor.csv
├── docs/
│   ├── ARCHITECTURE.md
│   ├── CODE_READING_CHECKLIST.md
│   ├── DATA_INTERFACE.md
│   └── REVIEW_AND_ROADMAP.md
├── models/
├── scripts/
│   └── generate_demo_data.py
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── fusion.py
│   ├── model.py
│   └── utils.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

## 7. 安装与启动

```bash
pip install -r requirements.txt
python scripts/generate_demo_data.py
python app.py
```

浏览器会打开 Gradio 页面。若不上传文件，会自动使用内置示例数据。

## 8. 每个模块现在负责什么

| 文件 | 输入 | 输出 | 当前作用 |
|---|---|---|---|
| `data_loader.py` | CSV路径 | DataFrame | 同步 CSV 诊断接口 |
| `preprocessing.py` | DataFrame | 处理后DataFrame | 窗口、滤波与归一化 |
| `feature_extraction.py` | 一个时间窗口 | 特征表 | CSV 诊断特征提取 |
| `fusion.py` | 多个特征表 | 融合特征 | CSV 诊断特征拼接 |
| `phm2010.py` | PHM2010特征CSV | 校验后的真实数据 | 数据接口和阶段定义 |
| `training.py` | 真实特征与标签 | 模型、指标和预测 | 跨刀具训练评估 |
| `model.py` | 特征表+模型包 | 磨损预测 | 模型加载与推理 |
| `app.py` | 数据+参数 | 波形+特征+结果 | 软件入口 |

## 9. 当前验收

- [x] 软件有明确目录结构
- [x] 有统一的多传感器数据格式
- [x] 能载入同步 CSV
- [x] 能选择时间窗口
- [x] 能显示 Force / Vibration / AE 波形
- [x] 有预处理、特征、融合、模型模块接口
- [x] 有 README 和架构说明
- [x] 有输入校验、原始/处理后波形对比和基础测试
- [x] 有时域与频域特征、三路特征级拼接
- [x] 接入 PHM2010 真实数据并训练可复现 Baseline
- [x] 完成留一刀具验证、模型保存与界面推理
- [x] 展示真实趋势、预测趋势、指标和特征重要性

## 10. 运行测试

```bash
python -m unittest discover -s tests -v
```

## 11. 你必须真正学会的内容

不要背代码。关闭源码后，能回答：

1. `DataFrame` 里每一行代表什么？
2. 为什么必须有 `timestamp`？
3. 为什么第一版假设三路信号已经同步？这个假设以后可能在哪里出问题？
4. `slice_window()` 的输入和输出是什么？
5. 为什么预处理必须放在特征提取之前？
6. `extract_basic_features()` 为什么按“一个窗口”提特征？
7. 为什么现在的 `placeholder_prediction()` 不能算科研模型？
8. 以后真正的多模态融合模块应该替换/扩展哪里？
