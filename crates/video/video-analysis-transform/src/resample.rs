//! Resampling of numeric features to a fixed interval.

use std::collections::BTreeMap;

use video_analysis_dataset::{FeatureRecord, FeatureValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Variants describing aggregation.
pub enum Aggregation {
    /// The count variant.
    Count,
    /// The sum variant.
    Sum,
    /// The min variant.
    Min,
    /// The max variant.
    Max,
    /// The mean variant.
    Mean,
}

/// Returns resample numeric features.
pub fn resample_numeric_features(
    features: &[FeatureRecord],
    interval_seconds: f64,
    aggregation: Aggregation,
) -> Vec<FeatureRecord> {
    if interval_seconds <= 0.0 || !interval_seconds.is_finite() {
        return Vec::new();
    }

    let mut buckets = BTreeMap::<(String, Option<String>, u64), Vec<f64>>::new();
    for feature in features {
        let FeatureValue::Number(value) = feature.value else {
            continue;
        };
        if !value.is_finite() {
            continue;
        }
        let Some(timestamp) = feature.timestamp else {
            continue;
        };
        if timestamp.seconds < 0.0 || !timestamp.seconds.is_finite() {
            continue;
        }
        let bucket_index = (timestamp.seconds / interval_seconds).floor() as u64;
        buckets
            .entry((feature.name.clone(), feature.scope.clone(), bucket_index))
            .or_default()
            .push(value);
    }

    buckets
        .into_iter()
        .filter_map(|((name, scope, bucket_index), values)| {
            aggregate(&values, aggregation).map(|value| {
                let mut feature = FeatureRecord::number(name, value)
                    .scope(format!("window:{bucket_index}"))
                    .attribute("aggregation", aggregation.as_str())
                    .attribute("interval_seconds", interval_seconds.to_string())
                    .attribute(
                        "window_start_seconds",
                        (bucket_index as f64 * interval_seconds).to_string(),
                    )
                    .attribute(
                        "window_end_seconds",
                        ((bucket_index + 1) as f64 * interval_seconds).to_string(),
                    );
                if let Some(scope) = scope {
                    feature = feature.attribute("source_scope", scope);
                }
                feature
            })
        })
        .collect()
}

impl Aggregation {
    /// Borrows this value as a str.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::Mean => "mean",
        }
    }
}

fn aggregate(values: &[f64], aggregation: Aggregation) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    Some(match aggregation {
        Aggregation::Count => values.len() as f64,
        Aggregation::Sum => values.iter().sum(),
        Aggregation::Min => values.iter().copied().reduce(f64::min)?,
        Aggregation::Max => values.iter().copied().reduce(f64::max)?,
        Aggregation::Mean => values.iter().sum::<f64>() / values.len() as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use video_analysis_dataset::TimestampRecord;

    #[test]
    fn resamples_numeric_feature_records() {
        let mut first = FeatureRecord::number("score", 2.0);
        first.timestamp = Some(TimestampRecord {
            pts: 0,
            timebase_num: 1,
            timebase_den: 1,
            seconds: 0.0,
        });
        let mut second = FeatureRecord::number("score", 4.0);
        second.timestamp = Some(TimestampRecord {
            pts: 1,
            timebase_num: 1,
            timebase_den: 1,
            seconds: 1.0,
        });

        let resampled = resample_numeric_features(&[first, second], 5.0, Aggregation::Mean);
        assert_eq!(resampled.len(), 1);
        assert_eq!(resampled[0].value, FeatureValue::Number(3.0));
    }
}
