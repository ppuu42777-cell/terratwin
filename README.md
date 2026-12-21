# TerraTwin — Sim2Real Gap Lab for Quadruped Robots

Quadruped policies that ace the simulator fall on black ice. TerraTwin measures
*why*: procedural terrain with true friction, a semantic perception layer that
confuses ice with tarmac in low light, domain randomization (friction noise,
sensor noise, actuation latency, payload mass, lighting), and three policies —
sim-trained baseline, a risk-aware safety controller (speed + gait adaptation),
and a privileged oracle — compared over seeded Monte Carlo batches.

- `index.html` — zero-dependency offline web demo (canvas terrain, animated
  episode, Monte Carlo ×200 per policy, JSON gap-report export).
- `sim_core.py` — pure-stdlib Python core: deterministic terrain generation,
  Coulomb traction physics, FIFO latency queue, perception confusion,
  proprioceptive residual estimation, CVaR risk control, report export.
- `test_sim.py` — 17 unit tests (`python3 -m unittest test_sim`).

Every number is reproducible from its seed. The headline metric is the
Sim2Real gap (oracle − baseline success) and how much of it the risk-aware
controller recovers without privileged information.

Built with AI assistance (Antigravity CLI / Gemini) — disclosed per hackathon rules.
