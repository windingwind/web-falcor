# Path tracing

Use the pass card for bounce limits. Reflection and transmission limits still obey the total surface limit. Check emissive and environment sampling before increasing the sample count.
Accumulate repeated samples with a fixed camera and scene. Clear accumulation when either changes. Treat one noisy frame as a diagnostic and confirm a suspected bias with more independent samples.
