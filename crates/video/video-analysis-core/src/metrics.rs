//! Per-frame metrics collected during detection.

use std::collections::{BTreeMap, BTreeSet};

/// Trait for metrics sink implementations.
pub trait MetricsSink {
    /// Sets metric.
    fn set_metric(&mut self, frame_index: u64, key: &str, value: f64);
}

#[derive(Debug, Default, Clone, PartialEq)]
/// Data type for metrics store.
pub struct MetricsStore {
    rows: BTreeMap<u64, BTreeMap<String, f64>>,
    keys: BTreeSet<String>,
}

impl MetricsStore {
    /// Returns rows.
    pub fn rows(&self) -> &BTreeMap<u64, BTreeMap<String, f64>> {
        &self.rows
    }

    /// Returns keys.
    pub fn keys(&self) -> impl Iterator<Item = &str> + '_ {
        self.keys.iter().map(String::as_str)
    }

    /// Returns get.
    pub fn get(&self, frame_index: u64, key: &str) -> Option<f64> {
        self.rows
            .get(&frame_index)
            .and_then(|row| row.get(key))
            .copied()
    }
}

impl MetricsSink for MetricsStore {
    fn set_metric(&mut self, frame_index: u64, key: &str, value: f64) {
        self.keys.insert(key.to_string());
        self.rows
            .entry(frame_index)
            .or_default()
            .insert(key.to_string(), value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_store_tracks_keys_and_values() {
        let mut metrics = MetricsStore::default();
        metrics.set_metric(7, "content_val", 12.5);
        assert_eq!(metrics.get(7, "content_val"), Some(12.5));
        assert_eq!(metrics.keys().collect::<Vec<_>>(), vec!["content_val"]);
    }

    #[test]
    fn metrics_store_accepts_dynamic_keys() {
        let mut metrics = MetricsStore::default();
        metrics.set_metric(7, "combined.content.raw", 12.5);
        assert_eq!(metrics.get(7, "combined.content.raw"), Some(12.5));
        assert_eq!(
            metrics.keys().collect::<Vec<_>>(),
            vec!["combined.content.raw"]
        );
    }
}
