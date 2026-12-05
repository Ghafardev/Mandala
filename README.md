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
3.  Loads a local model through a resident inference runtime (transformers or llama.cpp) and chats with it, with per-thread history and sampling controls — and can attach a recorded kernel run so the answer is grounded in the measured latency, reference error and GPU readings, not a description of them

**Built for AMD:**
- Runs on AMD Developer Cloud / MI300X / Radeon via ROCm
- Kernel layer: Triton + HIP
- Model runtime: PyTorch/ROCm with `transformers`, or `llama-cpp-python` for GGUF; ROCm libraries for telemetry. TensorFlow is not wired into the runtime.
- Backend: FastAPI (Python) | Frontend: React + Vite (TypeScript)

**Demo (Oct 18, 2026 MVP):**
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

**What the studio actually guarantees:**
- Model registration is permissive: a model that does not fit is still registered,
  its VRAM estimate is shown, and the **load** is what refuses on insufficient free
  VRAM. Registration stores metadata only and downloads no weights.
- The session is an HTTP-Only cookie. Repeated failed logins from one client are
  throttled (`MANDALA_LOGIN_MAX_ATTEMPTS`, `MANDALA_LOGIN_LOCKOUT_SECONDS`), rotating
  the password (`POST /api/auth/password`) signs out every older session, and a
  deployment that sets `MANDALA_COOKIE_SECURE=1` refuses to start if the signing key
  is still the shipped default.
- Copilot answers are bounded per account per day (`MANDALA_COPILOT_DAILY_LIMIT`) and
  can be restricted to a model allowlist (`MANDALA_COPILOT_ALLOWED_MODELS`); turns are
  stored per account so the sidebar survives a reload. Model loads, chat replies and
  kernel runs are listed in the header's **History** panel.
- The 3D graph is labelled *illustrative*: its ring placement is a schematic of the
  kernel graph, not a measured GPU topology or perf trace.

**Checks:** `python -m pytest -q`, `npm test` (Vitest), `npm run lint`
(`tsc --noEmit`) and `npm run build`; CI runs all four.
