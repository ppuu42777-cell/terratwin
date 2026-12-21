# MACHINE AGE (Devpost) — Submission Draft

Competition: https://machineage.devpost.com/ · Window 2027-01-01 → 2027-03-31 17:00 ET
Prizes: $5,000 / $3,000 / $2,000 cash (3 winners) + possible partner prizes/credits.
Eligibility: worldwide, 18+, solo or team ≤5 (join form says students; entrant is a
graduate student). No card/phone/real-name needed to register on Devpost.

IMPORTANT timing note: rules require meaningful original development *during*
2027-01-01–03-31. This prototype was prepared 2026-12-21 as research/prep;
during the window we will iterate in the open (new commits: real-photo terrain
priors, Isaac Lab export, learned risk model) so the submitted project is
substantially developed inside the competition period. Register on Devpost with
the existing account; do not submit before the window work is done.

## Project name
TerraTwin — Sim2Real Gap Lab for Quadruped Robots

## Description
Policies trained in simulation fail silently when the real world shifts:
friction drops, cameras confuse ice with tarmac, actuators lag. TerraTwin is a
reproducible lab that quantifies that gap. Procedural terrain (flat, grass,
gravel, mud, ice, slope) with true friction; a noisy semantic perception
layer; domain randomization sliders; and three policies — sim-trained
baseline, risk-aware safety controller, privileged oracle — evaluated over
seeded Monte Carlo batches. Output: success/fall/slip/energy per policy, the
Sim2Real gap in points, and how much of it safety control recovers.

## AI implementation
Semantic perception confusion model, proprioceptive residual estimation,
CVaR-style risk scoring driving gait/speed adaptation, Monte Carlo policy
evaluation. Python stdlib core (17 unit tests) + zero-dependency web demo.

## AI disclosure
Built with AI coding assistance (Antigravity CLI, Gemini Neon) under human
direction; algorithms and tests reviewed and run by the entrant.

## Demo / code
- Demo: https://ppuu42777-cell.github.io/terratwin/
- Repo: https://github.com/ppuu42777-cell/terratwin

## Video script (2–5 min, screen recording + AI narration, no on-camera)
0:00 Problem: sim-trained quadruped meets black ice.
0:30 Terrain + perception confusion tour; crank friction/sensor noise.
1:15 Baseline episode: bound gait, slips, fall.
2:00 Risk-aware episode: gait drops to crawl on ice, crosses.
2:45 Monte Carlo ×200: gap chart, recovery percentage, export JSON.
3:30 Python core + tests; roadmap inside the 90-day window.
