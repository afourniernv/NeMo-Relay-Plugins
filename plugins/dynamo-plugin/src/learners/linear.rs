// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Online linear regression with a Huber loss on log-transformed think time.

use super::{FEATURE_COUNT, Features, LearnerConfig, OnlineLearner, Optimizer};

const ADAGRAD_EPSILON: f64 = 1e-8;

/// A pooled linear model with a bounded residual gradient.
#[derive(Clone, Debug)]
pub(crate) struct LinearRegressor {
    config: LearnerConfig,
    weights: Features,
    squared_gradients: Features,
    samples: u64,
}

impl LinearRegressor {
    pub(crate) fn new(config: LearnerConfig) -> Self {
        let mut weights = [0.0; FEATURE_COUNT];
        weights[0] = 2.0_f64.ln().min(config.max_target_seconds.ln_1p());
        Self {
            config,
            weights,
            squared_gradients: [0.0; FEATURE_COUNT],
            samples: 0,
        }
    }
}

impl OnlineLearner for LinearRegressor {
    fn snapshot(&self) -> std::sync::Arc<dyn super::PredictionModel> {
        std::sync::Arc::new(super::FrozenModel(self.clone()))
    }

    fn predict(&self, features: &Features) -> f64 {
        bounded_prediction(&self.weights, features, &self.config)
    }

    fn learn(&mut self, features: &Features, target: f64) {
        let Some(target) = valid_target(features, target, &self.config) else {
            return;
        };
        let residual = dot(&self.weights, features) - target;
        if !residual.is_finite() {
            return;
        }
        let gradient = residual.clamp(-self.config.huber_delta, self.config.huber_delta);
        if update_weights(
            &mut self.weights,
            &mut self.squared_gradients,
            features,
            gradient,
            &self.config,
        ) {
            self.samples = self.samples.saturating_add(1);
        }
    }

    fn samples(&self) -> u64 {
        self.samples
    }
}

pub(super) fn valid_features(features: &Features) -> bool {
    features
        .iter()
        .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
}

pub(super) fn valid_target(
    features: &Features,
    target: f64,
    config: &LearnerConfig,
) -> Option<f64> {
    (valid_features(features) && target.is_finite() && target >= 0.0)
        .then(|| target.min(config.max_target_seconds.ln_1p()))
}

pub(super) fn dot(weights: &Features, features: &Features) -> f64 {
    weights.iter().zip(features).map(|(w, x)| w * x).sum()
}

pub(super) fn bounded_prediction(
    weights: &Features,
    features: &Features,
    config: &LearnerConfig,
) -> f64 {
    let max_target = config.max_target_seconds.ln_1p();
    let prediction = dot(weights, features);
    if valid_features(features) && prediction.is_finite() {
        prediction.clamp(0.0, max_target)
    } else {
        2.0_f64.ln().min(max_target)
    }
}

/// Commit a whole finite update, so a rejected coordinate cannot partly change the model.
pub(super) fn update_weights(
    weights: &mut Features,
    squared_gradients: &mut Features,
    features: &Features,
    residual_gradient: f64,
    config: &LearnerConfig,
) -> bool {
    let mut next_weights = *weights;
    let mut next_squared = *squared_gradients;
    for i in 0..FEATURE_COUNT {
        let regularization = if i == 0 { 0.0 } else { config.l2 * weights[i] };
        let gradient = residual_gradient * features[i] + regularization;
        let step = match config.optimizer {
            Optimizer::Sgd => config.learning_rate * gradient,
            Optimizer::Adagrad => {
                next_squared[i] += gradient * gradient;
                config.learning_rate * (gradient / (next_squared[i].sqrt() + ADAGRAD_EPSILON))
            }
        };
        next_weights[i] -= step;
        if !gradient.is_finite() || !next_squared[i].is_finite() || !next_weights[i].is_finite() {
            return false;
        }
    }
    *weights = next_weights;
    *squared_gradients = next_squared;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn features(value: f64) -> Features {
        let mut features = [0.0; FEATURE_COUNT];
        features[0] = 1.0;
        features[1] = value;
        features
    }

    #[test]
    fn starts_with_one_second_forecast() {
        let model = LinearRegressor::new(LearnerConfig::default());
        assert_eq!(model.predict(&features(0.5)), 2.0_f64.ln());
        assert_eq!(model.samples(), 0);
    }

    #[test]
    fn both_optimizers_learn_context_mapping() {
        for optimizer in [Optimizer::Sgd, Optimizer::Adagrad] {
            let mut model = LinearRegressor::new(LearnerConfig {
                optimizer,
                learning_rate: 0.1,
                l2: 0.0,
                ..LearnerConfig::default()
            });
            for _ in 0..5000 {
                model.learn(&features(0.0), 0.4);
                model.learn(&features(1.0), 1.6);
            }
            assert!((model.predict(&features(0.0)) - 0.4).abs() < 0.02);
            assert!((model.predict(&features(1.0)) - 1.6).abs() < 0.02);
            assert_eq!(model.samples(), 10_000);
        }
    }

    #[test]
    fn huber_caps_outlier_update_and_does_not_regularize_bias() {
        let config = LearnerConfig {
            optimizer: Optimizer::Sgd,
            learning_rate: 0.1,
            l2: 100.0,
            huber_delta: 0.25,
            ..LearnerConfig::default()
        };
        let mut model = LinearRegressor::new(config);
        let before = model.weights[0];
        model.learn(&features(0.0), f64::MAX);
        assert!((model.weights[0] - before - 0.025).abs() < 1e-12);
        model.learn(&features(0.0), 0.0);
        assert!((model.weights[0] - before).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_samples_without_partial_update() {
        let mut model = LinearRegressor::new(LearnerConfig::default());
        let initial = model.weights;
        for target in [f64::NAN, f64::INFINITY, -1.0] {
            model.learn(&features(0.5), target);
        }
        for feature in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            model.learn(&features(feature), 1.0);
            assert!(model.predict(&features(feature)).is_finite());
        }
        assert_eq!(model.weights, initial);
        assert_eq!(model.samples(), 0);

        // A finite but enormous optimizer step must not commit earlier coordinates.
        model.config.learning_rate = f64::MAX;
        model.config.huber_delta = 2.0;
        model.config.optimizer = Optimizer::Sgd;
        model.learn(&features(1.0), 3.0);
        assert_eq!(model.weights, initial);
        assert_eq!(model.samples(), 0);
    }

    #[test]
    fn zero_gradient_and_extreme_targets_remain_finite() {
        let mut model = LinearRegressor::new(LearnerConfig::default());
        model.learn(&features(0.0), 2.0_f64.ln());
        assert_eq!(model.weights[0], 2.0_f64.ln());
        for _ in 0..1000 {
            model.learn(&features(1.0), f64::MAX);
            let prediction = model.predict(&features(1.0));
            assert!(prediction.is_finite());
            assert!(prediction >= 0.0);
            assert!(prediction <= model.config.max_target_seconds.ln_1p());
        }
    }
}
