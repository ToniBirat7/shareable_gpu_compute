# Shareable GPU Compute (DSCP)

**Status:** Research prototype / feasibility phase.

The Decentralized Shareable Compute Protocol (DSCP) explores how to turn idle consumer GPUs into a collaborative, fault-tolerant pool for large-model training and inference. The project is motivated by the growing compute gap: cutting-edge LLMs require expensive, centralized clusters while millions of consumer GPUs sit idle.

DSCP’s goal is to democratize access to AI compute by forming a peer-to-peer “virtual GPU cluster” across the public internet. The extended white paper also refers to this concept by the codename **NeuroMesh**.

## Problem Statement
Modern LLMs demand enormous GPU fleets with low-latency interconnects. Academic labs, students, and indie developers rarely have access to such infrastructure. At the same time, consumer GPUs are abundant but fragmented and geographically distributed. Traditional data-parallel training breaks down on high-latency WANs, and single consumer GPUs often lack sufficient VRAM to host large models.

## Proposed Solution (Research Vision)
DSCP proposes a hybrid strategy that combines:
- **Swarm Parallelism (Hivemind-style):** Asynchronous gradient averaging via a DHT-based mesh to tolerate node churn.
- **Pipeline Parallelism:** Model layers are sharded across peers so large models can be executed across many small GPUs.
- **Quantization / Parameter-Efficient Training (e.g., LoRA):** Reduce memory footprint and communication overhead.
- **Redundancy & Validation:** Replicate tasks across nodes and validate results to mitigate unreliable peers.

The platform is conceived as a decentralized marketplace where contributors volunteer GPU/RAM for credits, and researchers submit training or inference jobs that are automatically partitioned and scheduled.

## What’s Implemented in This Repository
This repo contains a **proof-of-concept** focused on peer discovery and basic distributed training primitives:

### Backend (Compute Daemon)
- **`src/backend/engine.py`**: A FastAPI service that boots a Hivemind DHT node and exposes a `/status` endpoint.
- Logs its **visible multiaddresses** so peers can bootstrap against it.
- Detects CUDA availability and reports device information.

### Distributed Training Test
- **`shared_training_test.py`**: A simple two-peer demo using `hivemind.Optimizer` to synchronize gradients across a DHT mesh.

### Frontend Dashboard (Prototype)
- **`src/frontend/`**: Vite + React UI for local node visibility and metrics (early-stage).

### Setup Scripts
- **`setup_env.sh`**: Linux/WSL setup script for Miniconda + PyTorch + Hivemind.
- **`setup_node.ps1`**: Windows PowerShell automation for provisioning a secondary peer in WSL.
- **`verify_env.py`**: Quick CUDA + Hivemind sanity check.

## Getting Started (Research Prototype)

### Prerequisites
- Windows 10/11 with **WSL 2**
- NVIDIA GPU (RTX 30-series or newer recommended, 6 GB+ VRAM)
- CUDA-capable drivers

### Option A: Primary Node (WSL)
```bash
bash setup_env.sh
conda activate shareable_gpu
python verify_env.py
python src/backend/engine.py
```

### Option B: Secondary Peer (Automated)
Run in **Administrator PowerShell**:
```powershell
.\setup_node.ps1 -InstallDir "D:\\WSL_DSCP"
```
Adjust the drive letter and path to a location with sufficient disk space.

Once installed, open WSL:
```bash
conda activate shareable_gpu
python src/backend/engine.py --peers "PRIMARY_BOOTSTRAP_ADDRESS"
```

### Distributed Training Test
```bash
python shared_training_test.py
# Share the printed bootstrap command with a peer:
# python shared_training_test.py --peers "MULTIADDRESS"
```

### Frontend Dashboard
```bash
cd src/frontend
npm install
npm run dev
```
Visit `http://localhost:3000`.

### Default Ports
- **DHT / Hivemind:** `31337`
- **Backend API:** `8000`
- **Frontend dev server:** `3000`

## Architecture (Target Design)
The white papers in this repository describe the intended long-term architecture:
- **Contributor nodes** advertise GPU capabilities and accept tasks in sandboxed containers.
- A **scheduler/dispatcher** partitions jobs into fine-grained tasks and routes them to eligible peers.
- **Aggregation** stitches partial outputs or gradients, with redundancy and checkpointing for fault tolerance.
- A **credit or token system** rewards reliable contributors.

## Documentation
- **`PROJECT_WHITE_PAPER.pdf`** (repo root, included in this repo): Original DSCP vision and feasibility outline.
- **`PROJECT_WHITE_PAPER_V2.pdf`** (repo root, included in this repo): Expanded architecture, related work, and roadmap.
- **`Second_Peer_Guide.md`**: Step-by-step onboarding for a secondary peer.

## Roadmap (High-Level)
1. **Feasibility & MVP (Current)**: Validate multi-node connectivity and basic synchronization.
2. **Core Platform**: Robust scheduler, private peer discovery, dashboard maturation.
3. **Public Beta**: Packaging, installer, incentives, and larger-scale testing.

## Contributing
Contributions are welcome as the research prototype matures. If you’re interested in distributed ML systems, GPU scheduling, or decentralized networking, feel free to open issues or PRs.

## License
No license file is currently included in this repository. Earlier drafts reference MIT, but the license has not been finalized here—please consult the repository owner for current licensing.
