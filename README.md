# Mandala - AMD ROCm and Triton kernel inference for AI/LLM Training, with GUI interface.

<table>
  <tr>
    <td><img src="demonstration-info/mandalanewauthpage.PNG" width="300" alt="Login Page"></td>
    <td><img src="demonstration-info/mandalanodewidgetlatest.PNG" width="300" alt="Node Widget"></td>
  </tr>
  <tr>
    <td><img src="demonstration-info/mandala3dgraphlatest.PNG" width="300" alt="3d Graph"></td>
    <td><img src="demonstration-info/mandalalatest.PNG" width="300" alt="Homepage"></td>
  </tr>
</table>


**AMD Developer Hackathon ACT III — Track: Intelligent Industry**
**License: Apache 2.0 | Owner: Ghafardev | 2026**

 In Sanskrit, Mandala is the energy center. Here, Mandala is the command center that unifies ROCm, Triton, HIP, PyTorch & TensorFlow into one GUI — so you can engineer kernels and train LLMs without memorizing 1000 CLI commands.

**Problem:** AI development and training has complex tech stack, dependencies  and each tools has it's own command script. Beginners and even pros waste days for installing, setting, and trying to figure perfect tech stack / dependency workflows, writing command, code, and Triton kernels by hand in CLI.

**Solution:** Mandala is a low-code GUI dashboard that:
1.  simplified GUI node workflows of ROCm/HIP automatically
2.  Lets you develop, autotune, and deploy Triton kernels visually
3.  Trains LLMs with PyTorch/TensorFlow directly on AMD stack (ROCm)

**Built for AMD:**
- Runs on AMD Developer Cloud / MI300X / Radeon via ROCm
- Kernel layer: Triton + HIP
- AI layer: PyTorch, TensorFlow, ROCm libraries
- Backend: FastAPI (Python) | Frontend: Next.js

**Demo (Oct 18, 2026 MVP):**
- [Live Demo Video] 
- Runs at: http://localhost:3000 (frontend) + http://localhost:8000 (FastAPI)

**Quick Start:**
```bash
git clone https://github.com/Ghafardev/Mandala.git
cd Mandala

# Python engine — the dev command below starts it, so install it first.
python -m venv .venv
source .venv/bin/activate    # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

npm install
npm run dev   # FastAPI on :8000 and the UI on :3000, behind a health gate
```
