# V1.0 系统架构

## 真实数据 AI 主链路

```mermaid
flowchart LR
    A[PHM2010 真实高频传感器数据] --> B[每次切削统计特征]
    B --> C[945 次切削 x 12 个力/振动特征]
    C --> D[留一刀具交叉验证]
    D --> E[Gradient Boosting / Random Forest]
    E --> F[选择最佳模型并保存 joblib]
    F --> G[Gradio 推理 / 趋势 / 指标 / 特征解释]
```

## 原始 CSV 诊断链路

```mermaid
flowchart LR
    A[同步CSV\nForce / Vibration / AE] --> B[data_loader.py\n读取与字段检查]
    B --> C[preprocessing.py\n时间窗口 / 归一化 / 低通滤波]
    C --> D[feature_extraction.py\n时域 + 频域基础特征]
    D --> E[fusion.py\n三路特征级拼接 Baseline]
    E --> F[model.py\n预测接口]
    F --> G[app.py\n波形 / 特征 / 状态可视化]
```

## 今天明确的系统边界

1. **只先处理三路时间序列**：Force、Vibration、AE。
2. **默认数据已经按同一时间轴同步**。真实实验中的硬件同步、多采样率问题留作后续重点。
3. **不把 Feature Concatenation 当创新**，它只是未来所有融合算法必须超过的 Baseline。
4. **图像暂不进入 V1.0**。图像加入后，才会正式进入“时序 + 图像”的真正异构多模态表征问题。
5. **模型现在仍只留接口**。下一阶段训练分类/回归 Baseline，并保存预处理器、特征配置和模型版本。

## 下一版需要回答的问题

- 公开数据集中的字段如何映射到本系统接口？
- 多个传感器采样率不同时如何同步？
- 滑动窗口长度和步长怎么确定？
- 磨损标签 VB 与高频信号窗口如何对应？
- 三类传感器是否真的都提供互补信息？
