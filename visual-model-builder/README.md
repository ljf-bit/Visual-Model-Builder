# Visual Model Builder

Visual Model Builder 是一个面向机器学习学习者的可视化建模工作台。用户可以通过拖拽节点搭建神经网络、查看张量 shape 推导、生成 PyTorch 代码，并把 Dataset、DataLoader、Loss、Optimizer、Trainer、Metric 串成可运行的训练流程。

当前发布版本为 `1.0.0-beta.1`，定位是可本地运行、可端到端验证的 ML 可视化建模工作台。前端强调专业工作台体验，后端提供结构化校验、代码生成、数据集 inspection 和任务式训练 API。

项目保存格式当前为 `3.3.0`，模块容器为 `1.2.0`，模块视图状态为 `1.1.0`；这是数据格式版本，与应用发布版本相互独立。加载器无损兼容 2.x、3.0、3.1 和 3.2 项目。

## Feature Highlights

- 可视化建模：基于 React Flow 的节点画布，支持模型节点、数据节点和训练节点混合编排。
- Shape inference：后端按拓扑顺序推导每个节点的输入/输出 shape，并把错误映射回节点。
- DAG model execution：支持残差与多分支张量流，Add/Concat 按命名端口合并上游张量。
- Complex CNN blocks：支持 BatchNorm2d、Dropout、AvgPool2d、AdaptiveAvgPool2d、LeakyReLU、GELU，以及增强版 Conv2d。
- Reusable modules：支持模块定义、实例链、实例参数覆盖、BasicBlock 插入、定义编辑与 `.vmb-module.json` 导入导出；训练仍执行完整展开 DAG。
- Compact observability：Overview 可把语义一致的连续 Stage 堆叠显示，Stage 内可继续堆叠 Block，并可按首项/隐藏项/尾项逐层展开到真实内部节点。
- Model templates：提供轻量 Residual CNN、模块化 ResNet-18、Stage Stack Demo 和可插入当前图的 BasicBlock。
- PyTorch codegen：从可视化图生成可读的模型代码和训练脚本。
- Dataset inspection：支持 builtin、image_folder 和 csv 扩展入口，返回样本数、类别、split、input shape、warnings/errors。
- 任务式训练：新增 `/training-jobs` 生命周期接口，支持 queued/running/completed/failed/cancelled、进度轮询、日志和最佳努力取消。
- 双主题 UI：深色/浅色主题使用 CSS 变量管理，并通过 localStorage 持久化。
- 训练反馈：训练面板展示 readiness、diagnostics、loss/accuracy 曲线、运行日志、分析建议和 HTML 报告导出。
- 实验评估与可复现：训练后持久化 seed、config hash、project snapshot、runtime environment、验证集指标、confusion matrix、per-class precision/recall/F1，并提供后端 run history API。

## Tech Stack

Frontend:

- React + TypeScript + Vite
- Zustand 状态管理
- React Flow 画布
- CSS variables 主题系统

Backend:

- Python 3.11 + FastAPI
- Pydantic v2
- PyTorch / Torchvision runtime
- pytest 测试
- 单进程 in-memory training job store

## Architecture

```mermaid
flowchart LR
  A["React Workbench"] --> B["API Service Layer"]
  B --> C["FastAPI Routes"]
  C --> D["Graph IR"]
  D --> E["Validator"]
  D --> F["Shape Inference"]
  D --> G["PyTorch Codegen"]
  C --> H["Dataset Inspection"]
  C --> I["Training Job Store"]
  I --> J["ThreadPool Training Runtime"]
```

## Project Structure

```text
visual-model-builder/
  frontend/
    src/
      features/
        canvas/
        palette/
        inspector/
        codegen/
        training/
      hooks/
      registry/
      services/
      store/
      types/
    e2e/
    playwright.config.ts
  backend/
    app/
      api/
      schemas/
      services/
        graph_ir/
        validator/
        shape_infer/
        codegen/
        training_jobs.py
        training.py
      tests/
```

## Quick Start

Start backend:

```bash
cd backend
python -m uvicorn app.main:app --reload
```

Start frontend:

```bash
cd frontend
npm install
npm run dev
```

Open:

- Frontend: use the local URL printed by the Vite dev server.
- API docs: open `/docs` on the backend server URL.
- Health: open `/health` on the backend server URL.

## API

Compatibility endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Health check |
| POST | `/validate-graph` | Validate graph structure |
| POST | `/infer-shapes` | Infer node tensor shapes |
| POST | `/generate-code` | Generate PyTorch model code |
| POST | `/validate-training-graph` | Validate runnable training graph |
| POST | `/generate-training-code` | Generate training script |
| POST | `/diagnose-training-graph` | Return diagnostics and teaching insights |
| POST | `/inspect-dataset` | Inspect dataset configuration |
| POST | `/run-training` | Synchronous compatibility training run |

Training job endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/training-jobs` | Create an async training job |
| GET | `/training-jobs/{jobId}` | Poll status, progress, logs, diagnostics, insights and metadata |
| POST | `/training-jobs/{jobId}/cancel` | Request best-effort cancellation |
| GET | `/training-runs` | List persisted training runs from saved summaries |
| GET | `/training-runs/{runId}` | Load one persisted training summary |

## Testing

Frontend:

```bash
cd frontend
npm run lint
npm test
npm run build
```

Playwright E2E（首次运行先安装 Chromium）：

```bash
cd frontend
npx playwright install chromium
npm run test:e2e
```

E2E 会自动启动 Vite 与 FastAPI，覆盖模板载入、Stage/Block 展开、节点拖动隔离、模块定义编辑、PyTorch 代码生成和训练取消。若 `8000` 或 `4173` 端口已有对应服务，本地运行会复用它们。

Backend:

```bash
cd backend
python -m pytest app/tests -q
```

## Current Boundaries

- 首期执行模型限定为单个 `Input`、单个 `Output` 的无环 CNN 张量 DAG；不支持动态图控制流、RNN、Transformer 或多输入模型。
- `Add` 与 `Concat` 当前固定为两个输入；更多输入需要串联合并节点。
- 可复用模块限定为单张量输入、单张量输出的叶子模块，不支持递归模块嵌套；Stage 是可视化组织层，不是嵌套运行时模块。
- builtin `FakeData` 和本地图像目录支持训练；CSV 当前只提供 inspection/配置入口，尚未实现 CSV runtime 与回归训练闭环。
- 训练任务存储和调度是单进程、单 worker、内存队列；服务重启后任务状态不会恢复，取消是 best-effort。
- 训练记录与权重写入后端宿主机本地文件系统；路径语义以运行 FastAPI 的机器为准。
- 当前没有身份认证、多租户隔离、配额、分布式训练或远程对象存储，不应直接作为公网生产服务部署。

## Roadmap

- 增加持久化任务队列、恢复机制、资源配额和运行隔离，完成生产部署加固。
- 扩展到更多模型家族及多输入/多输出模块，同时保持画布与运行时语义一致。
- 完成 CSV runtime、回归指标和回归训练工作流。
- 增加认证、团队协作、远程制品存储和实验追踪集成。
