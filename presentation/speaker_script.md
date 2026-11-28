# Speaker script: "Coasting through the dark: GNSS outages at F1 speed"

Target: **2:00**, about 310 spoken words at a confident 155 words/min. Bold words are the ones to land; *[pause]* means a full beat of silence. Let the gap and off-model charts animate while you talk.

---

**1. Cover (0:00–0:12).** Six seconds. That's how long a Formula 1 car spends in the Monaco tunnel: over 400 metres at 211 km/h, with **no GPS at all**. When the signal comes back, the standard filter thinks the car is **236 metres away**, more than two football fields off. *[pause]*

**2. Question (0:12–0:25).** Without satellites, the receiver has to **guess** where the car went. Most receivers assume it **keeps going straight**. My question: is it better to assume the car **keeps turning**, and **how long** does that guess stay good?

**3. Method (0:25–0:50).** To grade a guess, you need the **right answer**. F1 position data is noisy, so I smoothed it into a clean path and used it as ground truth inside a simulation. The obvious smoothing said the car braked at **61 g**, which is impossible, so I checked it against the car's own speedometer instead. From that path I simulate real GPS signals, then test six ways of guessing, all tuned **without peeking at the answer**, on almost **3,000 outages** on tracks the system has never seen.

**4–5. Findings and gap sweep (0:50–1:22).** For a one-second outage, "keep turning, within the tyres' grip limit" **cuts the error in half**: 7.3 metres down to 3.2. But watch what happens as the gap grows. A turn **ends**, and a model that keeps turning drives off into the grass. By five seconds, plain "keep turning" is **20 percent worse than straight**. By ten seconds, **nothing beats a straight line**, except one thing: **knowing the track**. A previous lap as a map keeps the error under **7 metres**.

**6. Off-model (1:22–1:44).** Then I tried to **break my own model**. On a perfect circle, "keep turning" looks **46 times** better. That's the easy test. Through a chicane, an S-bend, **straight wins**. In a hairpin, **constant acceleration wins**. And the wrong guesses are **confidently wrong**: their confidence bubble misses the real car over 90 percent of the time.

**7. Takeaways (1:44–2:00).** So a smarter motion model buys you **two or three seconds**. After that, you need **outside information**: a map, or an inertial sensor. *[pause]* And the real lesson: **test your model where it's wrong, not where it's right.** Thank you.

---

## Delivery notes

- Open without "Hi, my name is…". Say "Six seconds" and wait one beat before the next word.
- Each technical idea gets a picture: "keeps going straight", "keeps turning", "knows the track", "confidence bubble". Gesture the straight line and the turn with your hand.
- If asked for rigor: paired tests over 2,895 outages, p below 10^-6, 95% CI 0.42–0.45 at one second (see Q&A).
- On slide 6, say "break my own model" with a slight smile. Instructors remember students who attack their own result.
- If you run long, cut "more than two football fields off" and "That's the easy test" (about 4 s).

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
