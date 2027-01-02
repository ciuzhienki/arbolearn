//! Device and build provenance shared by the control and board timers.
use arbolearn_burn::Device;
use serde_json::{Value, json};

pub fn backend() -> &'static str {
    // Mirrors default_device when features are unified.
    if cfg!(feature = "cpu") { "cpu" } else { "gpu" }
}

pub fn build(_device: &Device) -> Value {
    #[cfg(any(
        feature = "profile-graph",
        feature = "cube-adam",
        feature = "cube-root",
        feature = "cube-loss",
        feature = "cube-linear"
    ))]
    let eager_cuda = Some(arbolearn_burn::profile::eager_cuda(_device));
    #[cfg(not(any(
        feature = "profile-graph",
        feature = "cube-adam",
        feature = "cube-root",
        feature = "cube-loss",
        feature = "cube-linear"
    )))]
    let eager_cuda = None::<bool>;
    json!({
        "debug_assertions": cfg!(debug_assertions),
        "checked_gradients": true,
        "reuse_synced_scores": true,
        "cpu_fast": cfg!(feature="cpu-fast"),
        "row_losses": cfg!(any(feature="cpu-fast", feature="cube-loss")),
        "weighted_slope": cfg!(feature="cube-loss"),
        "cuda_fast": cfg!(feature="cuda-fast"),
        "cube_adam": cfg!(feature="cube-adam"),
        "adam_bias_f64": cfg!(feature="adam-bias-f64"),
        "joint_rows": cfg!(all(feature="profile-graph",feature="cube-lt")),
        "grouped_adam": cfg!(all(feature="profile-graph",feature="cube-adam")),
        "split_adam_kernels": cfg!(feature="cube-adam"),
        "packed_checks": cfg!(feature="cube-adam"),
        "grouped_refresh": cfg!(all(feature="profile-graph",feature="cube-loss",feature="cube-adam")),
        "mean_adjoint": cfg!(any(feature="cpu-fast", feature="cube-loss")),
        "cube_root": cfg!(feature="cube-root"),
        "cube_linear": cfg!(feature="cube-linear"),
        "activation_adjoint": cfg!(feature="cube-linear"),
        "cube_blas": cfg!(feature="cube-blas"),
        "cube_lt": cfg!(feature="cube-lt"),
        "fusion": cfg!(feature="fusion"),
        "autotune": cfg!(feature="autotune"),
        "resident": cfg!(feature="resident"),
        "profile_graph": cfg!(feature="profile-graph"),
        "profile_rolling": cfg!(feature="profile-rolling"),
        "eager_cuda": eager_cuda,
        "mlp_plan": cfg!(feature="mlp-plan")
    })
}
