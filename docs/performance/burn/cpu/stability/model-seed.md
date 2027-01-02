# Separate the Initialization Seed

The [study driver](study.py) supplies an optional seed for network weights. The original seed still determines legal action order, state features, and replay. The [worker](../../../../../crates/burn/bench/q_control.rs) passes the optional seed to `Student::with_seed` during initialization. Omitting the field preserves the original seed and JSON representation. Apply this document directly with `git apply` in a [disposable copy](README.md#repeat-the-training-study). Git reads the enclosed diff.

```diff
--- a/burn/bench/q_control/protocol.rs
+++ b/burn/bench/q_control/protocol.rs
@@ -69,6 +69,9 @@
     pub(super) inference: Inference,
     pub(super) method: Method,
     pub(super) seed: u64,
+    /// Experimental independent initialization. Omit on historical streams.
+    #[serde(skip_serializing_if = "Option::is_none")]
+    pub(super) model_seed: Option<u64>,
     pub(super) batch: usize,
     pub(super) steps: usize,
     /// Keep the learner across groups, returning losses after each group.
@@ -92,6 +95,7 @@
             inference: Inference::Resident,
             method: Method::Double,
             seed: 41,
+            model_seed: None,
             batch: 17,
             steps: 64,
             group_steps: None,
--- a/burn/bench/q_control.rs
+++ b/burn/bench/q_control.rs
@@ -129,4 +129,4 @@
 impl Student {
     fn new(data: &Problem) -> Result<Self> {
-        Self::with_seed(data, data.spec.seed)
+        Self::with_seed(data, data.spec.model_seed.unwrap_or(data.spec.seed))
     }
```
