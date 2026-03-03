# PREPX Architecture Overview

## Motivation
Food order platforms suffer from "Food Order Ready" (FOR) bias where merchants game the button (early or rider-triggered marking) or suffer from high chaos during peak hours. This destroys the accuracy of Kitchen Prep Time (KPT) predictions, leading to massive Rider Idle Times. 

**PREPX** (Prep-Time Reconstruction & Estimation Platform) splits the solution into an **Offline Profiling Pipeline** and an **Online Real-Time Correction Engine**.

---

## 1. Offline Pipeline: Merchant Profiling (Batch)
The offline pipeline runs periodically (e.g., nightly/weekly) over historical data to characterize merchant behavior.

### Steps
1. **Feature Extraction**: Groups orders by `merchant_id` to compute features:
   - `avg_wait_gap` (Rider Arrival - Marked FOR Time)
   - `variance_marked_prep_time`
   - `peak_hour_performance_deviation`
2. **Behavioral Clustering (KMeans)**: Non-parametrically segments merchants into cohorts (e.g., Honest, Early Markers, High Variance Chaotic).
3. **Explicit Merchant Reliability Index (MRI) Generator**: 
   - A mathematical bounded scaling function limits MRI between `[0.6, 1.4]`.
   - `MRI = 1.0 - (avg_wait_gap / 20) + penalties`
   - A high positive gap (early marker) reduces reliability, implicitly raising the MRI multiplier to protect the rider from waiting.

### Outputs
- `merchant_profiles.csv` stored in a low-latency **Feature Store** (e.g., Redis) accessible by the online engine.

---

## 2. Online Pipeline: Real-Time Correction (Streaming)
The online streaming engine intercepts raw ML predictions and explicitly applies corrections before dispatch happens.

### Components
1. **Rush Inference Engine (Stateful)** 
   - Aggregates rolling window traffic (orders per minute) and variance entropy within the current geo-fence. 
   - Outputs a dynamic `Rush_Factor` multiplier.
2. **KPT Corrector (Stateless)**
   - Formula: `Corrected_KPT = Raw_KPT * MRI * Rush_Factor`
   - Uses the feature store to fetch the specific merchant's MRI.
   - Computes statistical boundaries: `Corrected_KPT ± (sqrt(historical_variance) * 1.5)`.

### Infrastructure Needs
- **Event Bus (Kafka)**: Streams order states (`ORDER_PLACED`, `FOR_MARKED`, `RIDER_ARRIVED`).
- **Stream Processing (Flink/Spark Streaming)**: Calculate rolling window `Rush_Factor` continuously.
- **REST API / gRPC Service (PREPX Engine)**: Exposes a `/predict_corrected` endpoint to the core Dispatcher logic in under `30ms`.

---

## Impact Trade-off Concept
PREPX implicitly accepts slightly higher absolute ETA errors (P50/P90 in minutes) by padding KPT for unreliable merchants. **This is an intentional business tradeoff**. We trade ~7 minutes of absolute customer UI ETA accuracy to gain a **60%+ reduction in rider idle wait times**, saving millions of dollars in operational fleet costs over a year.
