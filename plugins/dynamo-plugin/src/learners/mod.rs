// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded online regressors sharing request-time features and a log-seconds target.

mod adaptive_tree;
mod linear;
mod quantile;
mod rls;

use adaptive_tree::AdaptiveTreeRegressor;
use linear::LinearRegressor;
use quantile::QuantileRegressor;
use rls::RlsRegressor;
use serde_json::{Map, Value, json};
use std::sync::Arc;

/// Preserve the original history columns in their existing order.
pub(crate) const HISTORY_FEATURE_COUNT: usize = 8;
/// Reserve one bounded one-hot slot for each configured harness.
pub(crate) const HARNESS_FEATURE_COUNT: usize = 8;
/// Keep the same model width when harness features are disabled or unknown (zero padding).
pub(crate) const FEATURE_COUNT: usize = HISTORY_FEATURE_COUNT + HARNESS_FEATURE_COUNT;
pub(crate) type Features = [f64; FEATURE_COUNT];
pub(crate) const FEATURE_NAMES: [&str; FEATURE_COUNT] = [
    "bias",
    "has_history",
    "last_gap_log1p",
    "ewma_gap_log1p",
    "sample_count_log1p",
    "turn_count_log1p",
    "session_age_log1p",
    "previous_response_log1p",
    "harness_slot_0",
    "harness_slot_1",
    "harness_slot_2",
    "harness_slot_3",
    "harness_slot_4",
    "harness_slot_5",
    "harness_slot_6",
    "harness_slot_7",
];
pub(crate) const FEATURE_SCHEMA: &str = "session_history_harness_v2";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Optimizer {
    Sgd,
    Adagrad,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LearnerConfig {
    pub(crate) optimizer: Optimizer,
    pub(crate) learning_rate: f64,
    pub(crate) l2: f64,
    pub(crate) huber_delta: f64,
    pub(crate) quantile: f64,
    pub(crate) forgetting_factor: f64,
    pub(crate) initial_covariance: f64,
    pub(crate) max_target_seconds: f64,
    pub(crate) tree_max_depth: usize,
    pub(crate) tree_grace_period: u64,
    pub(crate) tree_min_leaf_samples: u64,
    pub(crate) tree_split_confidence: f64,
    pub(crate) tree_tie_threshold: f64,
    pub(crate) tree_drift_threshold: f64,
}

impl Default for LearnerConfig {
    fn default() -> Self {
        Self {
            optimizer: Optimizer::Adagrad,
            learning_rate: 0.05,
            l2: 0.0001,
            huber_delta: 1.0,
            quantile: 0.5,
            forgetting_factor: 0.995,
            initial_covariance: 10.0,
            max_target_seconds: 86_400.0,
            tree_max_depth: 4,
            tree_grace_period: 64,
            tree_min_leaf_samples: 16,
            tree_split_confidence: 0.00001,
            tree_tie_threshold: 0.05,
            tree_drift_threshold: 5.0,
        }
    }
}

impl LearnerConfig {
    pub(crate) fn validate(self) -> Result<(), String> {
        for (name, value) in [
            ("learning_rate", self.learning_rate),
            ("huber_delta", self.huber_delta),
            ("initial_covariance", self.initial_covariance),
            ("tree_drift_threshold", self.tree_drift_threshold),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("learner.{name} must be finite and positive"));
            }
        }
        if !self.l2.is_finite() || self.l2 < 0.0 {
            return Err("learner.l2 must be finite and nonnegative".into());
        }
        if !self.quantile.is_finite() || self.quantile <= 0.0 || self.quantile >= 1.0 {
            return Err("learner.quantile must be in (0, 1)".into());
        }
        if !self.forgetting_factor.is_finite()
            || self.forgetting_factor <= 0.0
            || self.forgetting_factor > 1.0
        {
            return Err("learner.forgetting_factor must be in (0, 1]".into());
        }
        if !self.max_target_seconds.is_finite()
            || self.max_target_seconds < 1.0
            || self.max_target_seconds > u64::MAX as f64 / 1000.0
        {
            return Err(
                "learner.max_target_seconds must be between one and the timer range".into(),
            );
        }
        if self.tree_max_depth > 4
            || self.tree_grace_period == 0
            || self.tree_min_leaf_samples == 0
            || self.tree_min_leaf_samples > u64::MAX / 2
        {
            return Err(
                "tree depth must be at most four and sample periods must be positive".into(),
            );
        }
        if !self.tree_split_confidence.is_finite()
            || self.tree_split_confidence <= 0.0
            || self.tree_split_confidence >= 1.0
        {
            return Err("learner.tree_split_confidence must be in (0, 1)".into());
        }
        if !self.tree_tie_threshold.is_finite()
            || self.tree_tie_threshold < 0.0
            || self.tree_tie_threshold > 1.0
        {
            return Err("learner.tree_tie_threshold must be in [0, 1]".into());
        }
        Ok(())
    }

    pub(crate) fn parse(values: &Map<String, Value>) -> Result<Self, String> {
        let mut config = Self::default();
        for (name, value) in values {
            if name == "optimizer" {
                config.optimizer = match value.as_str() {
                    Some("sgd") => Optimizer::Sgd,
                    Some("adagrad") => Optimizer::Adagrad,
                    _ => return Err("learner.optimizer must be sgd or adagrad".into()),
                };
                continue;
            }
            if matches!(
                name.as_str(),
                "tree_max_depth" | "tree_grace_period" | "tree_min_leaf_samples"
            ) {
                let number = value
                    .as_u64()
                    .ok_or_else(|| format!("learner.{name} must be an integer"))?;
                match name.as_str() {
                    "tree_max_depth" => {
                        config.tree_max_depth = usize::try_from(number)
                            .map_err(|_| "learner.tree_max_depth is too large")?
                    }
                    "tree_grace_period" => config.tree_grace_period = number,
                    _ => config.tree_min_leaf_samples = number,
                }
                continue;
            }
            let field = match name.as_str() {
                "learning_rate" => &mut config.learning_rate,
                "l2" => &mut config.l2,
                "huber_delta" => &mut config.huber_delta,
                "quantile" => &mut config.quantile,
                "forgetting_factor" => &mut config.forgetting_factor,
                "initial_covariance" => &mut config.initial_covariance,
                "max_target_seconds" => &mut config.max_target_seconds,
                "tree_split_confidence" => &mut config.tree_split_confidence,
                "tree_tie_threshold" => &mut config.tree_tie_threshold,
                "tree_drift_threshold" => &mut config.tree_drift_threshold,
                _ => return Err(format!("unknown learner setting: {name}")),
            };
            *field = value
                .as_f64()
                .ok_or_else(|| format!("learner.{name} must be a number"))?;
        }
        config.validate()?;
        Ok(config)
    }

    pub(crate) fn as_json(self) -> Value {
        json!({
            "optimizer": match self.optimizer { Optimizer::Sgd => "sgd", Optimizer::Adagrad => "adagrad" },
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "huber_delta": self.huber_delta,
            "quantile": self.quantile,
            "forgetting_factor": self.forgetting_factor,
            "initial_covariance": self.initial_covariance,
            "max_target_seconds": self.max_target_seconds,
            "tree_max_depth": self.tree_max_depth,
            "tree_grace_period": self.tree_grace_period,
            "tree_min_leaf_samples": self.tree_min_leaf_samples,
            "tree_split_confidence": self.tree_split_confidence,
            "tree_tie_threshold": self.tree_tie_threshold,
            "tree_drift_threshold": self.tree_drift_threshold,
        })
    }
}

/// A published model version whose predictions are unaffected by later learner updates.
pub(crate) trait PredictionModel: Send + Sync + std::fmt::Debug + 'static {
    /// Return a finite, nonnegative log-time estimate from this model version.
    fn predict(&self, features: &Features) -> f64;
    /// Accepted labels included in this model version.
    fn samples(&self) -> u64;
}

/// Whether an update was applied immediately, accepted for later work, or refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UpdateOutcome {
    Applied,
    Queued,
    QueueFull,
    Stopped,
    Rejected,
}

impl UpdateOutcome {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::Queued => "queued",
            Self::QueueFull => "queue_full",
            Self::Stopped => "stopped",
            Self::Rejected => "rejected",
        }
    }
}

/// An owned learner that can move between threads and publish read-only model versions.
/// Features are bounded by the shared encoder; targets and predictions use log1p(seconds).
pub(crate) trait OnlineLearner: Send + Sync + std::fmt::Debug + 'static {
    /// Return a finite, nonnegative log-time estimate without updating the model.
    fn predict(&self, features: &Features) -> f64;
    /// Update from a previously captured feature vector and its now-observed target.
    fn learn(&mut self, features: &Features, target: f64);
    /// Cumulative accepted labels; rejected updates must leave this count unchanged.
    fn samples(&self) -> u64;
    /// Capture parameters and label count together, independently of future updates.
    fn snapshot(&self) -> Arc<dyn PredictionModel>;
    /// Apply a synchronous update; asynchronous adapters can override this to enqueue work.
    fn update(&mut self, features: &Features, target: f64) -> UpdateOutcome {
        let before = self.samples();
        self.learn(features, target);
        if self.samples() > before {
            UpdateOutcome::Applied
        } else {
            UpdateOutcome::Rejected
        }
    }
}

// Wrapping the clone keeps prediction methods distinct from the mutable learner API.
#[derive(Debug)]
struct FrozenModel<T>(T);

impl<T: OnlineLearner> PredictionModel for FrozenModel<T> {
    fn predict(&self, features: &Features) -> f64 {
        OnlineLearner::predict(&self.0, features)
    }

    fn samples(&self) -> u64 {
        OnlineLearner::samples(&self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LearnerKind {
    Linear,
    Quantile,
    Rls,
    AdaptiveTree,
}

/// Construct a configured built-in model after its settings have been validated.
pub(crate) fn build_learner(kind: LearnerKind, config: LearnerConfig) -> Box<dyn OnlineLearner> {
    match kind {
        LearnerKind::Linear => Box::new(LinearRegressor::new(config)),
        LearnerKind::Quantile => Box::new(QuantileRegressor::new(config)),
        LearnerKind::Rls => Box::new(RlsRegressor::new(config)),
        LearnerKind::AdaptiveTree => Box::new(AdaptiveTreeRegressor::new(config)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [LearnerKind; 4] = [
        LearnerKind::Linear,
        LearnerKind::Quantile,
        LearnerKind::Rls,
        LearnerKind::AdaptiveTree,
    ];

    fn example_features() -> Features {
        let mut features = [0.0; FEATURE_COUNT];
        features[..HISTORY_FEATURE_COUNT]
            .copy_from_slice(&[1.0, 1.0, 0.2, 0.3, 0.1, 0.1, 0.1, 0.2]);
        features
    }

    #[test]
    fn harness_slots_distinguish_equal_history_without_changing_frozen_snapshots() {
        let mut first = example_features();
        let mut second = first;
        first[HISTORY_FEATURE_COUNT] = 1.0;
        second[HISTORY_FEATURE_COUNT + 1] = 1.0;
        assert_eq!(
            first[..HISTORY_FEATURE_COUNT],
            second[..HISTORY_FEATURE_COUNT]
        );
        for kind in KINDS {
            let mut learner = build_learner(kind, LearnerConfig::default());
            let frozen = learner.snapshot();
            let initial = [frozen.predict(&first), frozen.predict(&second)];
            for index in 0..4096 {
                let (features, target) = if index % 2 == 0 {
                    (&first, 0.5)
                } else {
                    (&second, 2.5)
                };
                assert_eq!(learner.update(features, target), UpdateOutcome::Applied);
            }
            let published = learner.snapshot();
            assert!((published.predict(&first) - 0.5).abs() < 0.1, "{kind:?}");
            assert!((published.predict(&second) - 2.5).abs() < 0.1, "{kind:?}");
            assert_eq!(published.samples(), 4096);
            assert_eq!(frozen.samples(), 0);
            assert_eq!(frozen.predict(&first), initial[0]);
            assert_eq!(frozen.predict(&second), initial[1]);
        }
    }

    #[test]
    fn history_only_inputs_keep_the_same_reserved_feature_width() {
        let features = example_features();
        assert_eq!(FEATURE_COUNT, HISTORY_FEATURE_COUNT + HARNESS_FEATURE_COUNT);
        assert!(
            features[HISTORY_FEATURE_COUNT..]
                .iter()
                .all(|value| *value == 0.0)
        );
        assert_eq!(FEATURE_NAMES[HISTORY_FEATURE_COUNT], "harness_slot_0");
        assert_eq!(FEATURE_NAMES[FEATURE_COUNT - 1], "harness_slot_7");
    }

    #[test]
    fn published_snapshots_keep_parameters_and_sample_count_after_later_updates() {
        let features = example_features();
        for kind in KINDS {
            let mut learner = build_learner(kind, LearnerConfig::default());
            let frozen = learner.snapshot();
            let initial = frozen.predict(&features);
            assert_eq!(frozen.samples(), 0);
            for _ in 0..128 {
                assert_eq!(learner.update(&features, 3.0), UpdateOutcome::Applied);
            }
            let current = learner.snapshot();
            assert_eq!(current.samples(), 128);
            assert!((current.predict(&features) - initial).abs() > 0.001);
            assert_eq!(frozen.samples(), 0);
            assert_eq!(frozen.predict(&features), initial);
        }
    }

    #[test]
    fn snapshots_are_shareable_while_the_owned_learner_changes() {
        let features = example_features();
        let mut learner = build_learner(LearnerKind::Rls, LearnerConfig::default());
        let frozen = learner.snapshot();
        let initial = frozen.predict(&features);
        let barrier = Arc::new(std::sync::Barrier::new(5));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let snapshot = Arc::clone(&frozen);
            let ready = Arc::clone(&barrier);
            readers.push(std::thread::spawn(move || {
                ready.wait();
                for _ in 0..10000 {
                    assert_eq!(snapshot.predict(&features), initial);
                    assert_eq!(snapshot.samples(), 0);
                }
            }));
        }
        barrier.wait();
        for _ in 0..512 {
            assert_eq!(learner.update(&features, 2.5), UpdateOutcome::Applied);
        }
        for reader in readers {
            reader.join().expect("snapshot reader");
        }
        assert_eq!(learner.snapshot().samples(), 512);
        assert_eq!(frozen.samples(), 0);
    }

    #[test]
    fn rejected_updates_do_not_advance_or_change_a_published_model() {
        let features = example_features();
        for kind in KINDS {
            let mut learner = build_learner(kind, LearnerConfig::default());
            assert_eq!(learner.update(&features, 2.0), UpdateOutcome::Applied);
            let before = learner.snapshot();
            assert_eq!(learner.update(&features, f64::NAN), UpdateOutcome::Rejected);
            let after = learner.snapshot();
            assert_eq!(after.samples(), before.samples());
            assert_eq!(after.predict(&features), before.predict(&features));
        }
    }

    #[test]
    fn update_outcomes_have_distinct_stable_names() {
        for (outcome, name) in [
            (UpdateOutcome::Applied, "applied"),
            (UpdateOutcome::Queued, "queued"),
            (UpdateOutcome::QueueFull, "queue_full"),
            (UpdateOutcome::Stopped, "stopped"),
            (UpdateOutcome::Rejected, "rejected"),
        ] {
            assert_eq!(outcome.as_str(), name);
        }
    }

    #[test]
    fn configuration_round_trips_and_preserves_explicit_settings() {
        let defaults = LearnerConfig::default().as_json();
        assert_eq!(
            LearnerConfig::parse(defaults.as_object().unwrap())
                .unwrap()
                .as_json(),
            defaults
        );
        let custom = json!({"optimizer": "sgd", "learning_rate": 0.01,
            "quantile": 0.9, "tree_max_depth": 2});
        let config = LearnerConfig::parse(custom.as_object().unwrap()).unwrap();
        assert_eq!(config.optimizer, Optimizer::Sgd);
        assert_eq!(config.learning_rate, 0.01);
        assert_eq!(config.quantile, 0.9);
        assert_eq!(config.tree_max_depth, 2);
    }

    #[test]
    fn invalid_settings_fail_before_a_model_is_built() {
        for value in [
            json!({"unknown": 1}),
            json!({"learning_rate": "0.1"}),
            json!({"optimizer": "other"}),
            json!({"learning_rate": 0}),
            json!({"quantile": 1}),
            json!({"forgetting_factor": 0}),
            json!({"initial_covariance": -1}),
            json!({"tree_max_depth": 5}),
            json!({"tree_grace_period": 0}),
            json!({"tree_split_confidence": 1}),
            json!({"max_target_seconds": f64::MAX}),
        ] {
            assert!(
                LearnerConfig::parse(value.as_object().unwrap()).is_err(),
                "{value}"
            );
        }
    }
}
