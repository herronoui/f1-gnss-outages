# Speaker script: "Coasting through the dark: GNSS outages at F1 speed"

Target: **2:00**, about 310 spoken words at a confident 155 words/min. Bold words are the ones to land; *[pause]* means a full beat of silence. Let the gap and off-model charts animate while you talk.

---

**1. Cover (0:00–0:12).** Six seconds. That's how long a Formula 1 car spends in the Monaco tunnel: 417 metres at 211 km/h, with **zero satellites**. When the signal returns, a standard constant-velocity filter is **236 metres off**. *[pause]*

**2. Question (0:12–0:22).** So my question: when GNSS disappears, does a **turn-aware motion model** beat constant velocity, and **for how long**?

**3. Method (0:22–0:47).** Answering that honestly needs a **known answer**. F1 timing positions aren't surveyed, so a smoothed path becomes the truth inside a simulation. Standard cross-validation gave **61 g braking** at Suzuka, which is impossible, because the noise is **40-millisecond timing jitter**. So I tuned the smoothing against the car's own speed sensor. From that path I simulate pseudoranges and Doppler, then run one tightly coupled EKF with six motion models, tuned **without ever touching truth**, on **2,895 paired outages** across four unseen tracks.

**4–5. Findings and gap sweep (0:47–1:20).** At one second, a physics-constrained turn model cuts error from **7.3 to 3.2 metres**: 56 percent, p below ten to the minus six. But watch the curves **converge**. By five seconds, plain CTRA is **20 percent worse** than going straight, because it keeps turning after the corner ends. Bounding it by the friction ellipse keeps it 15 percent better. By ten seconds, **no kinematic model beats a straight line**. What does? A lap prior from a different driver: **6.6 metres** after ten seconds.

**6. Off-model (1:20–1:42).** Then I tried to **break my own model**. On a perfect constant turn, the usual test, CTRV looks **46 times** better. Through a chicane, **straight wins**. In a trail-braking hairpin, **constant acceleration wins**. And the wrong models are **confidently wrong**: their 95 percent ellipses hold the truth under 10 percent of the time.

**7. Takeaways (1:42–2:00).** So turn models buy you **two to three seconds**. Beyond that, the information must come from outside: a map, an IMU, or several models together. An in-model test would have overstated the benefit tenfold. *[pause]* **Testing where your model is wrong is the result.** Thank you.

---

## Delivery notes

- Open without "Hi, my name is…". Say "Six seconds" and wait one beat before the next word.
- Say "p below ten to the minus six" slowly; it's the moment the room hears rigor.
- On slide 6, say "break my own model" with a slight smile. Instructors remember students who attack their own result.
- If you run long, cut the friction-ellipse sentence on slide 5 (about 4 s).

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
