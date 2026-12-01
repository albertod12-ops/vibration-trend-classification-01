# Vibration Trend Classification

Entry for make.fun's **Vibration Trend Classification and Onset Estimation** ($20 USDC).

`main.py` (Python 3.13, stdlib only) classifies irregularly sampled vibration series into `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and estimates the change onset time. Method: floor removal, bimodal alignment, change scan with AR(1) guard, Rule C tail check, and a gated kink + three-segment onset estimator.
