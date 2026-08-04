# 基于 YOLOv8-PyTorch 的解耦式在线潜在域发现与类别保持对抗泛化实现方案

> 目标代码仓库：`https://github.com/HH276/yolov8-pytorch-master/releases/tag/v1.0`  
> 目标任务：基于日本、美国、印度等源域数据训练道路病害检测模型，并在训练阶段不访问目标域数据的前提下，提高模型在挪威、捷克、中国等未见域上的泛化能力。  
> 实现方式：在现有 YOLOv8-PyTorch 道路病害检测与原始领域泛化代码基础上，引入“独立风格空间 + 在线软聚类 + 单个软域判别器 + 类别判别保护”的新训练框架。

---

## 1. 文档目的

本文档用于指导 Codex 在现有项目中实现新的领域泛化方案。实现时应遵循以下原则：

1. 保留原有 YOLOv8 检测主干、检测头和检测损失；
2. 尽可能复用原有 FAB Triplet 或已有类别判别模块；
3. 不继续沿用“一个国家对应一个域”的硬标签设定；
4. 不使用 Student 或其 EMA Teacher 生成软聚类标签；
5. 风格空间、软域标签生成和域对抗必须严格解耦；
6. 第一版优先保证训练稳定、代码清晰、消融方便；
7. 不直接破坏原始训练脚本，新增独立训练入口和模块；
8. 所有关键模块均应支持通过配置文件开关启用或禁用。

---

## 2. 方法概述

新方案暂命名为：

**DOLDA：Decoupled Online Latent-Domain Discovery and Class-Preserving Adversarial Generalization**

中文可称为：

**解耦式在线潜在域发现与类别保持对抗泛化框架**

总体结构如下：

```text
                         ┌────────────────────────────┐
                         │ 冻结的独立风格编码器 ψ     │
                         └─────────────┬──────────────┘
                                       │
                            风格向量 s=[μ,σ]
                                       │
                          标准化 / 可选 PCA
                                       │
                       在线风格中心 c1,...,cK
                                       │
                         软域概率 q（detach）
                                       │
                                       ▼
输入图像 ──► YOLO Student ──► P3/P4/P5 ──► GRL ──► 单个 K 类域判别器
                │                  │
                │                  └────────► FAB Triplet / 类别判别约束
                ▼
            YOLO 检测损失
```

核心思想：

- 冻结的独立风格编码器负责定义风格空间；
- 在线聚类中心在固定风格空间中缓慢更新；
- 每张图像获得一个 K 维软伪域标签；
- 一个 K 分类域判别器尝试预测该软标签；
- YOLO Student 通过梯度反转层混淆域判别器；
- FAB Triplet 用于保护 D00、D10、D20、D40 之间的类别判别性；
- 域对抗不得更新风格编码器、PCA、软标签和聚类中心。

---

## 3. 与原方案的主要结构差异

### 3.1 原方案

原始领域泛化流程通常可以概括为：

```text
多个国家数据加载器
→ 多个冻结源域专家
→ 多个二分类判别器
→ GAN 式真假特征对抗
→ Triplet 类别约束
```

主要问题：

- 强依赖日本、美国、印度等人工域标签；
- 默认国家域是离散且彼此独立的；
- 多个判别器和多个专家增加训练复杂度；
- 域划分不能反映国家内部的风格差异；
- 对新增强风格和连续域偏移适应能力有限。

### 3.2 新方案

新流程为：

```text
统一源域数据加载器
→ 冻结独立风格编码器
→ 离线暖启动 + 在线 EMA 中心
→ K 维软伪域标签
→ 单个 K 分类域判别器
→ GRL 域对抗
→ FAB Triplet 类别保护
```

新方案不再需要：

- 国家 one-hot 域标签；
- 三个或多个源域专家；
- 每个域一个判别器；
- GAN 式交替真假优化；
- Student EMA Teacher 参与软聚类。

---

## 4. 实现前的仓库审查任务

Codex 在修改代码前，应先完成一次仓库结构审查，并在提交说明中记录以下内容：

1. 当前训练入口文件；
2. 当前 YOLOv8 模型定义文件；
3. Backbone、Neck、Head 的接口；
4. 是否已有独立的 `FeatExtor` 或多尺度特征输出；
5. 当前检测损失函数位置；
6. 原域判别器实现位置；
7. 原 FAB Triplet 实现位置；
8. 当前数据集类和 batch 返回格式；
9. 当前 checkpoint 保存与恢复逻辑；
10. 原训练脚本中与国家域数量硬编码有关的位置；
11. 是否存在多个数据加载器并行迭代逻辑；
12. 当前日志、TensorBoard、验证与 mAP 评估实现。

若实际仓库结构与本文档假设不一致，应以仓库实际代码为准调整文件位置，但不得改变本文档规定的模块职责和训练逻辑。

---

## 5. 建议新增目录与文件

建议新增以下结构：

```text
project_root/
├── dg_config.py
├── train_latent_dg.py
├── dg_modules/
│   ├── __init__.py
│   ├── style_encoder.py
│   ├── style_transform.py
│   ├── latent_domain_bank.py
│   ├── gradient_reverse.py
│   ├── soft_domain_discriminator.py
│   ├── dg_losses.py
│   ├── dg_schedulers.py
│   └── dg_metrics.py
├── tools/
│   ├── init_style_centers.py
│   ├── inspect_latent_domains.py
│   └── validate_dg_pipeline.py
└── outputs/
    └── latent_dg/
```

如项目已有 `utils/`、`core/`、`nets/` 等统一组织方式，可以将上述模块并入相应目录，但需保持职责清晰。

---

## 6. 配置文件设计

新增 `dg_config.py`，所有关键开关和超参数统一管理。

建议结构如下：

```python
DG_CONFIG = {
    "enabled": True,

    "data": {
        "use_unified_source_loader": True,
        "disable_mosaic_during_dg": True,
        "disable_mixup_during_dg": True,
        "style_view_use_weak_aug": True,
    },

    "style_encoder": {
        "enabled": True,
        "weights": "model_data/yolov8_s.pth",
        "feature_level": "feat1",
        "freeze": True,
        "use_channel_mean": True,
        "use_channel_std": True,
        "normalize_style_vector": True,
        "pca_enabled": True,
        "pca_dim": 128,
        "stats_path": "outputs/latent_dg/style_stats.npz",
        "pca_path": "outputs/latent_dg/style_pca.pkl",
    },

    "latent_domain": {
        "num_domains": 6,
        "init_method": "kmeans++",
        "centers_path": "outputs/latent_dg/latent_centers_k6.pth",
        "temperature": 0.2,
        "ema_momentum": 0.99,
        "confidence_floor": 0.2,
        "warmup_ratio": 0.10,
        "center_freeze_ratio": 0.60,
        "update_centers": True,
        "reinit_dead_centers": True,
        "dead_center_threshold": 0.005,
        "dead_center_patience": 5,
    },

    "adversarial": {
        "enabled": True,
        "feature_levels": ["p3", "p4"],
        "pooling": "gap",
        "projection_dim": 128,
        "hidden_dim": 256,
        "max_weight": 0.05,
        "schedule": "dann",
        "final_decay_ratio": 0.10,
        "use_confidence_weight": True,
        "grl_enabled": True,
    },

    "metric": {
        "enabled": True,
        "type": "fab_triplet",
        "weight": 0.1,
        "feature_level": "p5",
    },

    "logging": {
        "log_interval": 20,
        "save_domain_stats": True,
        "save_assignment_histogram": True,
        "save_center_distance_matrix": True,
        "save_entropy_curve": True,
    },

    "ablation": {
        "hard_assignment": False,
        "fixed_centers": False,
        "use_country_domain_labels": False,
        "use_multiple_discriminators": False,
        "disable_confidence_weight": False,
        "disable_metric_loss": False,
    },
}
```

要求：

- 所有模块不得在代码中硬编码 K；
- 所有路径不得散落在训练脚本中；
- 所有消融实验通过配置开关完成；
- 默认配置应对应主方案。

---

## 7. 数据组织与统一源域加载器

### 7.1 数据输入

将日本、美国、印度训练集组合为一个统一训练集：

```text
Japan_train.txt
USA_train.txt
India_train.txt
        ↓
combined_source_train.txt
```

也可以在 Dataset 初始化阶段传入多个 txt 后内部合并。

### 7.2 不使用国家域标签

Dataset 训练时只需要返回：

```python
images
targets
image_paths
```

可选返回：

```python
source_name
```

但 `source_name` 只能用于日志统计和可视化，不允许用于主方案域监督。

### 7.3 建议增加双视图

为避免强增强破坏风格判断，可让 Dataset 或训练循环构造两种视图：

```python
det_image   # 供 YOLO 检测训练使用
style_image # 供冻结风格编码器使用
```

推荐：

- `style_image` 使用 resize、letterbox、轻度翻转等弱增强；
- `det_image` 使用正常检测增强；
- 第一版联合 DG 阶段关闭 Mosaic 和 MixUp；
- 或仅在检测预热阶段使用 Mosaic / MixUp，域对抗开启后关闭。

原因：

- Mosaic 会把多个不同风格图像拼成一张图；
- MixUp 会混合两个域的风格；
- 这会导致图像级软域标签失去明确含义。

---

## 8. 模块一：冻结的独立风格编码器

文件：`dg_modules/style_encoder.py`

### 8.1 职责

1. 加载一份预训练 YOLOv8s 浅层网络；
2. 提取指定层特征，如 `feat1` 或 P3 前的浅层特征；
3. 不参与 Student 训练；
4. 不接收域对抗梯度；
5. 输出图像级风格向量。

### 8.2 参数冻结

初始化后执行：

```python
style_encoder.eval()

for param in style_encoder.parameters():
    param.requires_grad = False
```

训练循环中必须在 `torch.no_grad()` 下调用。

### 8.3 风格特征

设风格特征为：

\[
F_i^{style}=\psi(x_i)\in\mathbb{R}^{C\times H\times W}
\]

通道均值：

\[
\mu_{ic}
=
\frac{1}{HW}
\sum_{h,w}F_{ichw}^{style}
\]

通道标准差：

\[
\sigma_{ic}
=
\sqrt{
\frac{1}{HW}
\sum_{h,w}
(F_{ichw}^{style}-\mu_{ic})^2+\varepsilon
}
\]

最终风格向量：

\[
s_i=[\mu_i,\sigma_i]\in\mathbb{R}^{2C}
\]

建议接口：

```python
class FrozenStyleEncoder(nn.Module):
    def __init__(self, backbone, feature_level="feat1"):
        ...

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B, 3, H, W]
        # return: style_vectors [B, 2C]
        ...
```

### 8.4 严格要求

- 禁止从 Student 当前特征生成风格向量；
- 禁止从 Student EMA Teacher 生成风格向量；
- 禁止域损失反向更新风格编码器；
- 禁止将聚类中心注册为可训练参数；
- 风格编码器权重必须写入 checkpoint 配置或注明来源。

---

## 9. 模块二：风格标准化与 PCA

文件：`dg_modules/style_transform.py`

### 9.1 目的

风格向量可能维度较高，各维尺度也不同。建议：

1. 先统计训练集均值和标准差；
2. 对每一维做标准化；
3. 可选使用 PCA 降到 128 维；
4. 标准化参数和 PCA 参数固定，不参与训练。

### 9.2 处理流程

\[
\tilde s_{id}
=
\frac{s_{id}-m_d}{v_d+\varepsilon}
\]

PCA：

\[
z_i = W_{\mathrm{PCA}}\tilde s_i
\]

建议接口：

```python
class StyleTransform:
    def fit(self, style_vectors):
        ...

    def transform(self, style_vectors):
        ...

    def save(self, stats_path, pca_path):
        ...

    @classmethod
    def load(cls, stats_path, pca_path):
        ...
```

### 9.3 设备问题

若 PCA 使用 sklearn 离线拟合，在线训练中可将 PCA 均值和投影矩阵转为 Torch Tensor，直接在 GPU 上完成矩阵运算，避免每个 batch 在 CPU 与 GPU 之间频繁拷贝。

---

## 10. 模块三：离线中心初始化脚本

文件：`tools/init_style_centers.py`

### 10.1 输入

- 统一源域训练集；
- 冻结风格编码器；
- 风格标准化配置；
- PCA 配置；
- 潜在域数 K。

### 10.2 输出

建议保存：

```text
outputs/latent_dg/style_stats.npz
outputs/latent_dg/style_pca.pkl
outputs/latent_dg/latent_centers_k6.pth
outputs/latent_dg/init_cluster_report.json
```

### 10.3 执行流程

1. 遍历所有源域训练图像；
2. 提取风格向量；
3. 保存原始风格向量缓存；
4. 拟合标准化统计量；
5. 可选拟合 PCA；
6. 转换全部风格向量；
7. 使用 K-means++ 初始化 K 个中心；
8. 保存中心；
9. 输出每个中心的样本数量；
10. 输出中心间距离矩阵；
11. 输出各国家在潜在域中的分布，仅供分析；
12. 不使用国家标签参与聚类。

### 10.4 初始化方法

主方法：

```python
init_method = "kmeans++"
```

后续消融支持：

```python
init_method = "ffs"
```

第一版无需同时实现复杂聚类算法，但代码接口应保留扩展能力。

---

## 11. 模块四：在线潜在域中心库

文件：`dg_modules/latent_domain_bank.py`

### 11.1 数据结构

中心应使用 `register_buffer()`：

```python
self.register_buffer("centers", initial_centers)
self.register_buffer("occupancy_ema", torch.zeros(K))
self.register_buffer("dead_steps", torch.zeros(K, dtype=torch.long))
```

不得使用：

```python
nn.Parameter
```

### 11.2 软分配

距离：

\[
d_{ik}=\|s_i-c_k\|_2^2
\]

软域概率：

\[
q_{ik}
=
\frac{
\exp(-d_{ik}/\tau)
}{
\sum_{j=1}^{K}\exp(-d_{ij}/\tau)
}
\]

接口：

```python
@torch.no_grad()
def soft_assign(self, style_vectors: torch.Tensor) -> torch.Tensor:
    # style_vectors: [B, D]
    # return q: [B, K]
    ...
```

### 11.3 聚类置信度

熵：

\[
H_i=-\sum_{k=1}^{K}q_{ik}\log(q_{ik}+\varepsilon)
\]

归一化置信度：

\[
r_i=1-\frac{H_i}{\log K}
\]

加入下限：

\[
w_i=r_{\min}+(1-r_{\min})r_i
\]

接口：

```python
@torch.no_grad()
def confidence(self, q: torch.Tensor) -> torch.Tensor:
    # return confidence: [B]
    ...
```

### 11.4 中心 EMA 更新

当前 batch 第 k 个中心的加权均值：

\[
\bar s_k
=
\frac{
\sum_iq_{ik}s_i
}{
\sum_iq_{ik}+\varepsilon
}
\]

中心更新：

\[
c_k
\leftarrow
\beta c_k+(1-\beta)\bar s_k
\]

要求：

- 只在 `torch.no_grad()` 中更新；
- 只在配置允许的训练阶段更新；
- 若 batch 内某中心权重和过小，则跳过该中心更新；
- 在分布式训练中需对分子和分母做 all-reduce。

### 11.5 死中心处理

维护占用率：

\[
u_k
\leftarrow
\rho u_k
+
(1-\rho)\frac{1}{B}\sum_iq_{ik}
\]

若连续若干 epoch：

\[
u_k<u_{\min}
\]

则将中心重新初始化为：

- 当前 batch 中距离已有中心集合最远的样本；
- 或近期缓存中高熵且距离已有中心较远的样本。

第一版可先记录死中心，不立即重置；第二版再启用自动重置。配置中保留开关。

### 11.6 推荐接口

```python
class LatentDomainBank(nn.Module):
    def __init__(
        self,
        initial_centers: torch.Tensor,
        temperature: float = 0.2,
        ema_momentum: float = 0.99,
        confidence_floor: float = 0.2,
    ):
        ...

    @torch.no_grad()
    def soft_assign(self, style_vectors):
        ...

    @torch.no_grad()
    def confidence(self, q):
        ...

    @torch.no_grad()
    def update(self, style_vectors, q, enabled=True):
        ...

    @torch.no_grad()
    def occupancy(self, q):
        ...

    def extra_state_dict(self):
        ...
```

---

## 12. 模块五：梯度反转层

文件：`dg_modules/gradient_reverse.py`

实现标准 GRL。

### 12.1 前向

\[
\operatorname{GRL}(z)=z
\]

### 12.2 反向

\[
\frac{\partial\operatorname{GRL}}{\partial z}
=
-\lambda I
\]

示例：

```python
class GradientReverseFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = coeff
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.coeff * grad_output, None


class GradientReversal(nn.Module):
    def forward(self, x, coeff=1.0):
        return GradientReverseFunction.apply(x, coeff)
```

### 12.3 权重位置约定

避免对抗权重被重复乘两次。

推荐两种方式二选一：

方案 A：

- GRL 内使用动态系数；
- 总损失中域损失权重固定为 1。

方案 B：

- GRL 系数固定为 1；
- 总损失中乘动态 \(\lambda_{\mathrm{adv}}\)。

本项目建议使用方案 A，代码更直观：

```python
reversed_feature = grl(feature, coeff=lambda_adv)
loss_total = loss_det + loss_domain + lambda_metric * loss_metric
```

文档、日志和代码中必须统一这一约定。

---

## 13. 模块六：单个 K 分类软域判别器

文件：`dg_modules/soft_domain_discriminator.py`

### 13.1 输入特征

建议使用 Student 中层多尺度特征：

- P3；
- P4。

不建议第一版直接对最浅层特征施加强域对抗，因为细裂缝检测高度依赖低层边缘和纹理。

### 13.2 特征融合

对每个尺度做 GAP：

\[
z_i^{(3)}=\operatorname{GAP}(P_3)
\]

\[
z_i^{(4)}=\operatorname{GAP}(P_4)
\]

分别投影后拼接：

\[
z_i=
[
W_3z_i^{(3)},
W_4z_i^{(4)}
]
\]

### 13.3 判别器结构

```text
P3 → GAP → Linear/1×1Conv → 128 ┐
                                ├→ concat → FC(256) → ReLU → Dropout → FC(K)
P4 → GAP → Linear/1×1Conv → 128 ┘
```

建议接口：

```python
class SoftDomainDiscriminator(nn.Module):
    def __init__(
        self,
        in_channels,
        projection_dim=128,
        hidden_dim=256,
        num_domains=6,
        dropout=0.2,
    ):
        ...

    def forward(self, features):
        # features contains p3 and p4
        # return logits: [B, K]
        ...
```

### 13.4 为什么只使用一个判别器

主方案不得使用 K 个二分类判别器。原因：

- 所有潜在域共享同一 Student 特征；
- 一个 K 分类器可直接拟合完整软域分布；
- 参数更少；
- 训练目标更清楚；
- 更适合软标签交叉熵；
- 消除旧方案多个判别器输入相似的问题。

多判别器仅保留为消融选项。

---

## 14. 模块七：软域损失

文件：`dg_modules/dg_losses.py`

### 14.1 软标签交叉熵

域判别器输出 logits：

\[
a_i\in\mathbb{R}^{K}
\]

预测概率：

\[
\hat q_i=\operatorname{softmax}(a_i)
\]

单样本软域损失：

\[
\ell_i^{domain}
=
-\sum_{k=1}^{K}
q_{ik}\log(\hat q_{ik}+\varepsilon)
\]

加入置信度：

\[
\mathcal L_{domain}
=
\frac{
\sum_iw_i\ell_i^{domain}
}{
\sum_iw_i+\varepsilon
}
\]

建议直接使用：

```python
log_probs = F.log_softmax(logits, dim=1)
per_sample_loss = -(q * log_probs).sum(dim=1)
loss = (confidence * per_sample_loss).sum() / (
    confidence.sum() + eps
)
```

### 14.2 硬标签消融

当 `hard_assignment=True`：

```python
hard_labels = q.argmax(dim=1)
loss = F.cross_entropy(logits, hard_labels)
```

### 14.3 置信度消融

当 `disable_confidence_weight=True`：

```python
confidence = torch.ones_like(confidence)
```

### 14.4 重要限制

- `q` 必须 detach；
- `confidence` 必须 detach；
- 域损失不能更新风格编码器；
- 域损失不能更新聚类中心；
- 域损失只能通过 GRL 更新 Student，通过正常梯度更新域判别器。

---

## 15. 类别判别保护模块

优先复用现有 FAB Triplet 实现。

### 15.1 作用

道路病害检测中：

- D00、D10 依赖裂缝方向；
- D20 依赖网状局部纹理；
- D40 依赖坑槽边缘与形态。

域对抗过强可能将这些有用的细粒度纹理一并去除，因此必须保留类别判别损失。

### 15.2 第一版要求

1. 不重写现有 FAB Triplet；
2. 适配新的统一 batch；
3. 保留原有正负样本构造方式；
4. 保证其特征来源与原实验尽量一致；
5. 增加配置开关；
6. 单独记录其损失值和有效样本数。

### 15.3 总损失

若 GRL 内部已经使用动态权重：

\[
\mathcal L_{total}
=
\mathcal L_{YOLO}
+
\mathcal L_{domain}
+
\lambda_{metric}\mathcal L_{FABtrip}
\]

若 GRL 系数固定为 1，则：

\[
\mathcal L_{total}
=
\mathcal L_{YOLO}
+
\lambda_{adv}\mathcal L_{domain}
+
\lambda_{metric}\mathcal L_{FABtrip}
\]

项目中必须统一使用其中一种。

---

## 16. 对抗权重调度

文件：`dg_modules/dg_schedulers.py`

推荐 DANN 式调度：

\[
\lambda_{adv}(p)
=
\lambda_{max}
\left(
\frac{2}{1+\exp(-10p)}-1
\right)
\]

其中：

- \(p\) 为联合训练阶段内的归一化进度；
- 预热阶段 \(\lambda_{adv}=0\)；
- 最后 10% 可线性衰减。

建议初值：

```text
lambda_adv_max = 0.05
lambda_metric = 0.1
```

第一版消融建议：

```text
lambda_adv_max ∈ {0.02, 0.05, 0.10}
```

---

## 17. 三阶段训练策略

### 17.1 阶段一：检测与中心暖启动

训练进度：

```text
0% ～ 10%
```

执行：

- 正常 YOLO 检测训练；
- FAB Triplet 可启用；
- 计算风格向量；
- 计算 q；
- EMA 更新中心；
- 不启用域对抗。

即：

\[
\lambda_{adv}=0
\]

### 17.2 阶段二：联合训练

训练进度：

```text
10% ～ 60%
```

执行：

- YOLO 检测训练；
- FAB Triplet；
- 软域对抗；
- 域对抗权重逐步增加；
- 中心继续 EMA 更新；
- 记录中心占用率和平均熵。

### 17.3 阶段三：固定潜在域空间

训练进度：

```text
60% ～ 100%
```

执行：

- 冻结聚类中心；
- 继续根据固定中心计算 q；
- 继续软域对抗；
- 继续 FAB Triplet；
- 最后约 10% 衰减域对抗权重。

---

## 18. 一个 batch 的完整训练流程

训练入口：`train_latent_dg.py`

伪代码如下：

```python
for epoch in range(start_epoch, total_epochs):
    model.train()
    domain_discriminator.train()

    for batch in train_loader:
        det_images = batch["det_images"].to(device)
        style_images = batch["style_images"].to(device)
        targets = batch["targets"]

        progress = compute_training_progress(...)
        lambda_adv = adv_scheduler(progress)

        # A. 独立风格路径：完全无梯度
        with torch.no_grad():
            raw_style = style_encoder(style_images)
            style_vec = style_transform.transform(raw_style)

            q = latent_bank.soft_assign(style_vec)
            confidence = latent_bank.confidence(q)

            if should_update_centers(epoch, progress):
                latent_bank.update(style_vec, q)

            q = q.detach()
            confidence = confidence.detach()

        # B. Student 检测前向
        outputs, features = model(
            det_images,
            return_features=True,
        )

        loss_det, det_loss_items = detection_loss(
            outputs,
            targets,
        )

        # C. 软域对抗
        if dg_enabled and lambda_adv > 0:
            domain_features = {
                "p3": features["p3"],
                "p4": features["p4"],
            }

            reversed_features = {
                key: grl(value, coeff=lambda_adv)
                for key, value in domain_features.items()
            }

            domain_logits = domain_discriminator(
                reversed_features
            )

            loss_domain = soft_domain_loss(
                domain_logits,
                q,
                confidence,
            )
        else:
            loss_domain = zero_scalar(device)

        # D. 类别判别保护
        if metric_enabled:
            loss_metric = fab_triplet_loss(
                features,
                targets,
                ...
            )
        else:
            loss_metric = zero_scalar(device)

        # E. 总损失
        loss_total = (
            loss_det
            + loss_domain
            + metric_weight * loss_metric
        )

        optimizer.zero_grad(set_to_none=True)
        loss_total.backward()
        optimizer.step()

        # Student EMA 仅用于验证与推理
        model_ema.update(model)

        log_training_state(...)
```

---

## 19. 模型前向接口修改

建议模型支持：

```python
outputs, features = model(images, return_features=True)
```

其中：

```python
features = {
    "p3": p3,
    "p4": p4,
    "p5": p5,
}
```

要求：

1. `return_features=False` 时保持原有推理行为；
2. 不破坏现有验证和预测代码；
3. 特征层名称在配置与代码中统一；
4. 返回的是 Student 当前特征；
5. 风格编码器使用独立网络，不复用这些特征生成 q。

若现有项目已经使用：

```python
feat1, feat2, feat3 = FeatExtor(images)
outputs = detector(feat1, feat2, feat3)
```

则可先保持这种方式，并在训练脚本中构造统一的 `features` 字典。

---

## 20. 优化器设计

新方案不再需要 GAN 式交替训练。

建议单个优化器，多个参数组：

```python
optimizer = torch.optim.AdamW(
    [
        {
            "params": student_backbone.parameters(),
            "lr": lr_main,
        },
        {
            "params": detection_head.parameters(),
            "lr": lr_main,
        },
        {
            "params": domain_discriminator.parameters(),
            "lr": lr_domain,
        },
        {
            "params": metric_head.parameters(),
            "lr": lr_metric,
        },
    ],
    weight_decay=weight_decay,
)
```

不得加入优化器：

- 冻结风格编码器；
- 风格标准化参数；
- PCA；
- 聚类中心；
- q；
- 置信度。

---

## 21. Checkpoint 保存与恢复

Checkpoint 至少应包含：

```python
checkpoint = {
    "epoch": epoch,
    "global_step": global_step,

    "student": model.state_dict(),
    "domain_discriminator": domain_discriminator.state_dict(),
    "optimizer": optimizer.state_dict(),
    "lr_scheduler": lr_scheduler.state_dict(),

    "latent_domain_bank": latent_bank.state_dict(),
    "latent_domain_extra": latent_bank.extra_state_dict(),

    "model_ema": model_ema.state_dict() if model_ema else None,

    "dg_config": DG_CONFIG,
}
```

风格编码器权重若来自固定预训练文件，可不重复保存，但必须在 checkpoint 中记录权重路径和哈希信息。

恢复训练后必须保证：

- 中心值一致；
- 占用率一致；
- 死中心计数一致；
- 对抗调度进度一致；
- Student EMA 一致；
- 配置与 checkpoint 不冲突。

---

## 22. 日志与可视化

文件：`dg_modules/dg_metrics.py`

每个 epoch 至少记录：

### 22.1 检测相关

- 总检测损失；
- box loss；
- class loss；
- DFL loss；
- 源域验证 mAP50；
- 各类别 AP。

### 22.2 域对抗相关

- 域损失；
- 域判别器软标签交叉熵；
- 域判别器 argmax 准确率，仅供参考；
- 当前 \(\lambda_{adv}\)；
- 平均 q 熵；
- 平均聚类置信度；
- 各潜在域占用率；
- 中心间最小、最大、平均距离；
- 死中心数量。

### 22.3 类别保护相关

- FAB Triplet 损失；
- 有效 anchor 数；
- 有效 positive / negative 数；
- 各类别参与数量。

### 22.4 建议保存的图

```text
assignment_hist_epoch_x.png
center_distance_epoch_x.png
entropy_curve.png
domain_occupancy_curve.png
loss_curves.png
```

可选输出：

- 不同国家在潜在域中的分布；
- t-SNE / UMAP 风格空间；
- Student 域判别特征可视化。

这些国家统计只能用于分析，不参与训练。

---

## 23. 单元测试与管线验证

新增：`tools/validate_dg_pipeline.py`

至少检查以下内容。

### 23.1 风格编码器测试

- 输出形状正确；
- 参数全部冻结；
- 两次相同输入输出一致；
- backward 后无梯度；
- Student 更新后风格编码器输出不变。

### 23.2 软分配测试

- q 形状为 `[B, K]`；
- q 每行和接近 1；
- q 无 NaN / Inf；
- 温度减小时分配更尖锐；
- 相同样本对最近中心概率最高。

### 23.3 中心更新测试

- EMA 公式正确；
- 空中心不更新；
- 冻结阶段中心不变化；
- update 在无梯度环境中执行；
- checkpoint 恢复后中心一致。

### 23.4 GRL 测试

对同一简单网络：

- 无 GRL 时梯度方向正常；
- 使用 GRL 后输入梯度方向相反；
- 判别器参数梯度方向不被反转。

### 23.5 域损失测试

- one-hot q 时与普通 CE 一致；
- 均匀 q 时损失可正常计算；
- confidence 为 0 时样本不贡献损失；
- q 不产生梯度；
- confidence 不产生梯度。

### 23.6 一步训练测试

使用 2～4 张图运行一个 batch：

- 前向通过；
- 反向通过；
- Student 有梯度；
- 域判别器有梯度；
- 风格编码器无梯度；
- 中心无梯度；
- 无 NaN；
- checkpoint 可保存。

---

## 24. 实现顺序

Codex 应按以下顺序提交代码，避免一次性大改。

### 阶段 0：仓库审查

- 确认实际文件结构；
- 写出修改映射；
- 不改训练逻辑。

### 阶段 1：Baseline 复现保护

- 原始训练入口保持可用；
- 新增 `train_latent_dg.py`；
- 确认 baseline 能运行。

### 阶段 2：统一数据加载器

- 合并多个源域；
- 支持双视图；
- 暂不加入 DG 模块。

### 阶段 3：模型多尺度特征输出

- 返回 P3/P4/P5；
- 保持推理兼容。

### 阶段 4：冻结风格编码器

- 完成风格向量提取；
- 完成标准化与 PCA；
- 编写测试。

### 阶段 5：离线中心初始化

- 完成 `init_style_centers.py`；
- 保存中心与报告。

### 阶段 6：固定中心软域监督

- 暂不在线更新中心；
- 实现 q、置信度；
- 验证输出稳定。

### 阶段 7：GRL 与单个 K 分类判别器

- 实现软域损失；
- 验证一次训练；
- 先关闭 FAB Triplet。

### 阶段 8：在线 EMA 中心

- 加入暖启动；
- 加入中期冻结；
- 加入占用率日志。

### 阶段 9：接入 FAB Triplet

- 适配统一 batch；
- 验证检测和类别损失。

### 阶段 10：Checkpoint、日志与消融开关

- 完成断点恢复；
- 完成配置化；
- 完成训练报告。

---

## 25. 推荐初始超参数

| 参数 | 推荐初值 |
|---|---:|
| 潜在域数量 K | 6 |
| 风格层 | 冻结 YOLOv8s 的 feat1 |
| 风格表示 | 通道均值 + 标准差 |
| PCA 维度 | 128 |
| 中心初始化 | K-means++ |
| 软分配温度 \(\tau\) | 0.2 |
| 中心 EMA \(\beta\) | 0.99 |
| 置信度下限 | 0.2 |
| 对抗特征 | P3 + P4 |
| 域判别器 | 单个 K 分类 MLP |
| 最大 GRL 系数 | 0.05 |
| FAB Triplet 权重 | 0.1 |
| 域对抗启动 | 训练进度 10% |
| 中心冻结 | 训练进度 60% |
| 对抗衰减 | 最后 10% |
| Mosaic / MixUp | 联合 DG 阶段关闭 |

---

## 26. 必须支持的消融实验

配置文件应能够直接运行以下实验：

| 编号 | 实验 |
|---|---|
| A0 | YOLOv8s Baseline |
| A1 | Baseline + 国家域 one-hot 对抗 |
| A2 | 固定离线 K-means 硬伪域对抗 |
| A3 | 固定离线软伪域对抗 |
| A4 | 在线 EMA 软聚类 + 软域对抗 |
| A5 | A4 + 熵置信度 |
| A6 | A5 + FAB Triplet |
| A7 | A6 + 道路风格增强 |

关键结构消融：

1. Student 特征生成 q；
2. Student EMA Teacher 生成 q；
3. 冻结独立风格编码器生成 q；
4. 单个 K 分类判别器；
5. K 个二分类判别器；
6. 固定中心；
7. 全程在线中心；
8. 中期冻结中心；
9. K-means++ 初始化；
10. FFS 初始化；
11. \(K\in\{3,4,6,8\}\)；
12. P3、P4、P3+P4 域特征；
13. 无类别保护；
14. FAB Triplet 类别保护。

---

## 27. 目标域与超参数选择约束

领域泛化训练过程中不得使用目标域数据选择超参数。

不得根据以下目标域结果选择 K、温度、损失权重或训练轮数：

- Norway；
- Czech；
- China Drone；
- China Motorcycle；
- 其他未见域。

推荐使用源域留一验证：

```text
Japan + USA 训练，India 验证
Japan + India 训练，USA 验证
USA + India 训练，Japan 验证
```

最终超参数根据三组源域留一验证平均结果确定。

目标域只用于最终一次报告。

---

## 28. 道路图像增强约束

可选增强池：

```text
轻度频域风格变化
曝光变化
色温变化
轻度模糊
JPEG 压缩
轻度阴影
轻度湿润外观
```

禁止或谨慎使用：

- 过强模糊；
- 大角度旋转；
- 激进透视变换；
- 随机擦除覆盖病害；
- 使路面变成不真实颜色的频域增强；
- 改变 D00 与 D10 方向语义的增强；
- 强度过大的 Mosaic 和 MixUp。

第一版不要求实现复杂增强模块，先完成主框架。增强作为后续独立模块加入。

---

## 29. 训练稳定性保护

实现以下保护：

1. 所有概率计算加入 `eps`；
2. 使用 `log_softmax` 避免数值不稳定；
3. 中心更新前检查 NaN / Inf；
4. 中心范数异常时跳过更新并报警；
5. 域损失异常大时记录 q、logits、confidence；
6. 支持梯度裁剪；
7. 支持 AMP；
8. AMP 下中心更新仍使用 float32；
9. 域判别器 logits 不手动 softmax 后再传普通 CE；
10. checkpoint 保存前验证中心与模型均无 NaN。

---

## 30. 分布式训练兼容

若项目支持 DDP，需注意：

1. 每个 GPU 本地计算风格向量；
2. 中心更新时对以下量 all-reduce：

\[
\sum_iq_{ik}s_i
\]

和

\[
\sum_iq_{ik}
\]

3. 所有 GPU 使用相同中心；
4. 死中心状态同步；
5. checkpoint 只由 rank 0 保存；
6. 日志统计做全局聚合。

第一版若只支持单 GPU，应在代码中明确注释 DDP 尚未启用，不得假装兼容。

---

## 31. 完成标准

代码实现完成后，应满足以下条件。

### 31.1 功能标准

- 原始 Baseline 训练脚本仍可运行；
- 新训练脚本可独立运行；
- 可加载预训练 YOLOv8s；
- 可初始化并加载风格中心；
- 可计算 K 维软域标签；
- 可进行在线中心更新；
- 可在指定阶段冻结中心；
- 可完成单个 K 分类域对抗；
- 可接入 FAB Triplet；
- 可保存和恢复训练；
- 可运行所有主要消融开关。

### 31.2 梯度标准

训练一步后：

- Student Backbone 有检测梯度和反向域梯度；
- 检测头有检测梯度；
- 域判别器有正常分类梯度；
- FAB Triplet 模块有类别判别梯度；
- 风格编码器无梯度；
- PCA 无梯度；
- q 无梯度；
- confidence 无梯度；
- 聚类中心无梯度。

### 31.3 日志标准

至少输出：

```text
loss_total
loss_det
loss_domain
loss_metric
lambda_adv
q_entropy_mean
confidence_mean
domain_occupancy
center_distance_min
center_distance_mean
dead_center_count
```

---

## 32. Codex 最终交付内容

Codex 完成任务后，应提供：

1. 修改文件清单；
2. 新增文件清单；
3. 每个模块职责说明；
4. 训练命令；
5. 中心初始化命令；
6. Baseline 命令；
7. 主方案命令；
8. 消融实验命令示例；
9. checkpoint 恢复命令；
10. 单元测试命令；
11. 已知限制；
12. 尚未实现的可选功能；
13. 一个最小 batch 的成功训练日志；
14. 风格编码器无梯度的验证结果；
15. 聚类中心无梯度但会 EMA 变化的验证结果。

---

## 33. 示例命令

以下仅为建议格式，实际参数名应根据项目命令行风格调整。

### 33.1 初始化风格中心

```bash
python tools/init_style_centers.py \
  --train-txt data/combined_source_train.txt \
  --weights model_data/yolov8_s.pth \
  --num-domains 6 \
  --pca-dim 128 \
  --output-dir outputs/latent_dg
```

### 33.2 Baseline

```bash
python train_latent_dg.py \
  --config configs/baseline.yaml \
  --dg-enabled false
```

### 33.3 主方案

```bash
python train_latent_dg.py \
  --config configs/dolda_k6.yaml \
  --centers outputs/latent_dg/latent_centers_k6.pth
```

### 33.4 固定软聚类消融

```bash
python train_latent_dg.py \
  --config configs/dolda_fixed_soft.yaml \
  --latent-domain.update-centers false
```

### 33.5 关闭 FAB Triplet

```bash
python train_latent_dg.py \
  --config configs/dolda_k6.yaml \
  --metric.enabled false
```

---

## 34. 关键实现禁区

Codex 不得采用以下实现：

1. 用 Student 当前特征生成 q；
2. 用 Student EMA Teacher 生成 q；
3. 让域对抗损失更新风格编码器；
4. 将中心定义为 `nn.Parameter` 并通过梯度更新；
5. 对检测损失使用聚类置信度降权；
6. 用目标域数据选择 K 或超参数；
7. 默认使用国家标签作为主方案域标签；
8. 在一个 batch 中先更新中心，再用更新后的中心重新生成同一批 q；
9. 对 q 不 detach；
10. 对 confidence 不 detach；
11. 同时在 GRL 和总损失中重复乘 \(\lambda_{adv}\)；
12. 用多个输入完全相同的判别器代替单个 K 分类器作为主方案；
13. 在未验证梯度流的情况下直接进行长时间训练；
14. 破坏原始 Baseline 代码路径。

---

## 35. 最终主方案总结

最终主方案应实现为：

```text
冻结独立风格编码器
→ feat1 风格统计 [μ,σ]
→ 标准化与 PCA
→ K-means++ 离线初始化
→ 在线 EMA 风格中心
→ K 维软域概率 q
→ 熵置信度加权
→ Student P3+P4
→ GRL
→ 单个 K 分类域判别器
→ 软标签交叉熵
→ FAB Triplet 类别保护
→ YOLO 检测训练
```

完整目标为：

\[
\mathcal L_{\mathrm{total}}
=
\mathcal L_{\mathrm{YOLO}}
+
\mathcal L_{\mathrm{domain}}
+
\lambda_{\mathrm{metric}}
\mathcal L_{\mathrm{FABtrip}}
\]

其中域对抗强度通过 GRL 的动态系数控制。

本方案的关键创新点不是单纯“在线聚类”，而是：

1. 使用潜在风格替代人工国家域；
2. 使用连续软概率替代 one-hot 域标签；
3. 将风格空间与域不变特征学习彻底解耦；
4. 使用在线中心提高潜在域划分的适应性；
5. 使用类别判别约束保护道路病害细粒度特征；
6. 使用一个 K 分类域判别器简化并明确对抗过程。
