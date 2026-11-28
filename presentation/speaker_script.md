# Speaker script: "Coasting through the dark: GNSS outages at F1 speed"

Target: **2:00** for 7 main slides (~300 words at ~150 words/min). Slides 8–13 are backups for Q&A.
Bold words are the ones to land. The gap and off-model charts animate on arrival in the web deck; let each play while you talk.

| # | Slide | Time | Cumulative |
|---|-------|------|-----------|
| 1 | Cover (Monaco tunnel animation) | 10 s | 0:10 |
| 2 | The question in plain words | 15 s | 0:25 |
| 3 | How I tested it | 20 s | 0:45 |
| 4 | Three findings | 15 s | 1:00 |
| 5 | Error as the gap grows (animated) | 25 s | 1:25 |
| 6 | Off-model stress test (animated) | 20 s | 1:45 |
| 7 | Takeaways | 15 s | 2:00 |

Backups: 8 Monaco tunnel diagnosis · 9 reference truth · 10 uncertainty honesty · 11 partial sky and smoothing · 12 feedback map · 13 limitations.

---

**1. Cover.** A Formula 1 car enters the Monaco tunnel at over 200 kilometres per hour, and every satellite disappears for **six seconds**. The filter can only coast on its motion model; each colour is a different guess.

**2. Question.** When they return, how far off is the filter? Three guesses: **keep going straight**, the usual default; **keep turning**, a turn-aware model; or **follow the track** you already know. My question: does the turn-aware model beat constant velocity, and does that still hold as the gap grows from one to ten seconds?

**3. Method.** I need a **known answer**: raw F1 positions, smoothed and checked against the car's speed sensor, with GPS pseudoranges and Doppler simulated from that path. One tightly coupled filter, six motion models, tuned **without truth**, and almost **3,000 outages** on four tracks it has never seen.

**4. Findings.** Three findings. One: for a one-second gap, a turn-aware model with physical limits cuts error by **56 percent**. Two: around **four seconds** that advantage disappears. Three: knowing the track fixes it, with **32 times** lower error at five seconds.

**5. Gap sweep.** As the gap grows: in the blue zone, under three seconds, every turn-aware model beats going straight. Then the curves **converge**: by five seconds plain CTRA is worse than constant velocity, because it keeps extrapolating a turn that already ended. Only the **lap prior** stays bounded, about seven metres after ten seconds.

**6. Off-model.** Next, manoeuvres the turn model doesn't expect. On a constant turn, CTRV wins. Through a chicane, **going straight wins**. In a trail-braking hairpin, **constant acceleration wins**. No single model is right everywhere.

**7. Takeaways.** Under three seconds, use a **constrained turn model** and keep Doppler. Beyond four, bring **prior information**: a map or an IMU. Keep every satellite: three already give almost full accuracy. And report **honest uncertainty**: the straight-line filter is confidently wrong when it fails. Thank you.

---

## Likely questions (with answers ready)

**Q: Why trust a smoothed spline as truth if FastF1 isn't exact?**
Inside the simulation it *is* the truth by construction: every pseudorange is computed from it, so errors are measured exactly. Realism only needs it to be physically plausible, which the independent speed channel (RMS 1.9–3.1 m/s) and the g-limits confirm. Smoothing attenuates peak braking (3.8 g vs ~5 g real), so the reported errors are a **lower bound** for real cars.

**Q: Isn't the map model cheating?**
It uses information the others don't have, so it's reported as a separate class. The map comes from a **different driver's** lap (median 1–2 m line offset), never from the test lap. It is optimistic because it's the same session; a map from another day would be a bit worse.

**Q: Why is CTRA worse than CV at long gaps?**
It extrapolates both the turn rate and the braking. F1 braking lasts ~1–2 s, so after that a constant −4 g deceleration predicts the car stopping or reversing. CTRA-P fixes this with decaying acceleration and a friction-ellipse limit, which is why it stays slightly better than CV up to 5 s.

**Q: Why did you add Doppler?**
Real receivers output it, and it makes the onset state (speed, heading, yaw rate) observable. Without it, turn-model 1-s error rises about 3.7× (3.2 m → 12.0 m). It's reported as an ablation.

**Q: How do you know the tuning didn't favour one model?**
Each model's process noise maximises the innovation likelihood on the two **training** tracks; no truth is used. That choice is within 5% of a truth-tuned oracle on 2-s gaps for every kinematic model (15% for the lap prior), and all results are on four unseen tracks.

**Q: Statistical significance?**
2,895 outage starts per model on the test tracks. Paired Wilcoxon tests give p < 1e-6 for every model-vs-CV comparison; 95% confidence intervals use a moving-block bootstrap because adjacent starts are correlated.

**Q: Why is the filter overconfident even with full sky (NEES 24–85)?**
The simulated pseudoranges include 60-s Gauss–Markov errors (atmosphere, ephemeris, multipath) that the filter models as white noise. Time-correlated errors do not average down. The fix is per-satellite bias states or R inflation; it's listed as a limitation.

**Q: Why does the extended RTS smoother get worse for CTRA?**
It linearizes about the filtered path, which is hundreds of metres wrong inside a long gap. The linear CV smoother is exact, which is why it works. An iterated (Gauss–Newton) smoother is the standard fix.

**Q: What would you do next?**
Tightly couple an IMU and wheel speed, run an IMM across CV/CA/CTRA-P since no single model wins, and validate on real receiver logs.
