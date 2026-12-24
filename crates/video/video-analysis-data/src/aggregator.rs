//! Groups records into buckets and summarizes each stream.

use std::collections::BTreeMap;

use numbers_core::RunningStats;
use video_analysis_core::{DetectError, Result, Timestamp};

use crate::bucket::{
    AudioSummary, BucketConfig, BucketMode, DataBucket, NumericSummary, StreamSummary, TextSummary,
    VectorSummary, VideoSummary,
};
use crate::record::{DataPayload, DataRecord, DataStreamKind};

/// Data type for bucket aggregator.
pub struct BucketAggregator {
    config: BucketConfig,
    active: Option<BucketAccumulator>,
    next_bucket_index: u64,
}

impl BucketAggregator {
    /// Creates a new value.
    pub fn new(config: BucketConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            active: None,
            next_bucket_index: 0,
        })
    }

    /// Adds push to this value.
    pub fn push(&mut self, record: DataRecord<'_>) -> Result<Vec<DataBucket>> {
        let mut completed = Vec::new();

        if self.starts_new_bucket(&record)? {
            if let Some(active) = self.active.take() {
                completed.push(active.finish());
            }
        }

        if self.active.is_none() {
            let bucket_index = self.bucket_index_for(&record)?;
            self.active = Some(BucketAccumulator::new(bucket_index, self.config.mode));
            if !matches!(self.config.mode, BucketMode::FixedDuration { .. }) {
                self.next_bucket_index += 1;
            }
        }

        if let Some(active) = self.active.as_mut() {
            active.push(record, self.config.max_vector_dimensions);
        }

        if self.active_is_complete() {
            if let Some(active) = self.active.take() {
                completed.push(active.finish());
            }
        }

        Ok(completed)
    }

    /// Returns finish.
    pub fn finish(&mut self) -> Option<DataBucket> {
        self.active.take().map(BucketAccumulator::finish)
    }

    /// Returns config.
    pub fn config(&self) -> BucketConfig {
        self.config
    }

    fn starts_new_bucket(&self, record: &DataRecord<'_>) -> Result<bool> {
        let Some(active) = &self.active else {
            return Ok(false);
        };

        match self.config.mode {
            BucketMode::FixedDuration { .. } => {
                let next_index = self.bucket_index_for(record)?;
                if next_index < active.bucket_index {
                    return Err(DetectError::InvalidArgument(
                        "records must be ordered by bucket timestamp".to_string(),
                    ));
                }
                Ok(next_index > active.bucket_index)
            }
            BucketMode::RecordCount { records } => Ok(active.records >= records),
            BucketMode::ByteSize { bytes } => Ok(active.records > 0
                && active.estimated_bytes + record.estimated_bytes() as u64 > bytes),
        }
    }

    fn active_is_complete(&self) -> bool {
        let Some(active) = &self.active else {
            return false;
        };

        match self.config.mode {
            BucketMode::FixedDuration { .. } => false,
            BucketMode::RecordCount { records } => active.records >= records,
            BucketMode::ByteSize { bytes } => active.estimated_bytes >= bytes,
        }
    }

    fn bucket_index_for(&self, record: &DataRecord<'_>) -> Result<u64> {
        match self.config.mode {
            BucketMode::FixedDuration { seconds } => {
                let timestamp = record.timestamp.ok_or_else(|| {
                    DetectError::InvalidArgument(
                        "fixed-duration buckets require record timestamps".to_string(),
                    )
                })?;
                let record_seconds = timestamp.seconds();
                if record_seconds < 0.0 || !record_seconds.is_finite() {
                    return Err(DetectError::InvalidArgument(
                        "record timestamp must be finite and non-negative".to_string(),
                    ));
                }
                Ok((record_seconds / seconds).floor() as u64)
            }
            BucketMode::RecordCount { .. } | BucketMode::ByteSize { .. } => {
                Ok(self.next_bucket_index)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct BucketAccumulator {
    bucket_index: u64,
    mode: BucketMode,
    records: u64,
    estimated_bytes: u64,
    start_timestamp: Option<Timestamp>,
    end_timestamp: Option<Timestamp>,
    streams: BTreeMap<String, StreamAccumulator>,
}

impl BucketAccumulator {
    fn new(bucket_index: u64, mode: BucketMode) -> Self {
        Self {
            bucket_index,
            mode,
            records: 0,
            estimated_bytes: 0,
            start_timestamp: None,
            end_timestamp: None,
            streams: BTreeMap::new(),
        }
    }

    fn push(&mut self, record: DataRecord<'_>, max_vector_dimensions: usize) {
        let estimated_bytes = record.estimated_bytes() as u64;
        self.records += 1;
        self.estimated_bytes += estimated_bytes;
        update_first_timestamp(&mut self.start_timestamp, record.timestamp);
        update_last_timestamp(&mut self.end_timestamp, record.timestamp);

        let stream = self
            .streams
            .entry(record.stream_id.to_string())
            .or_default();
        stream.push(record, estimated_bytes, max_vector_dimensions);
    }

    fn finish(self) -> DataBucket {
        DataBucket {
            bucket_index: self.bucket_index,
            mode: self.mode,
            records: self.records,
            estimated_bytes: self.estimated_bytes,
            start_timestamp: self.start_timestamp,
            end_timestamp: self.end_timestamp,
            streams: self
                .streams
                .into_iter()
                .map(|(stream_id, summary)| (stream_id, summary.finish()))
                .collect(),
        }
    }
}

#[derive(Debug, Default, Clone)]
struct StreamAccumulator {
    records: u64,
    estimated_bytes: u64,
    first_sequence: Option<u64>,
    last_sequence: Option<u64>,
    first_timestamp: Option<Timestamp>,
    last_timestamp: Option<Timestamp>,
    payload_counts: BTreeMap<DataStreamKind, u64>,
    video: VideoSummary,
    audio: AudioSummary,
    text: TextSummary,
    numeric: RunningStats,
    vector: VectorAccumulator,
}

impl StreamAccumulator {
    fn push(&mut self, record: DataRecord<'_>, estimated_bytes: u64, max_vector_dimensions: usize) {
        self.record_metadata(&record, estimated_bytes);
        self.push_payload(record.payload, max_vector_dimensions);
    }

    fn record_metadata(&mut self, record: &DataRecord<'_>, estimated_bytes: u64) {
        self.records += 1;
        self.estimated_bytes += estimated_bytes;
        self.first_sequence.get_or_insert(record.sequence);
        self.last_sequence = Some(record.sequence);
        update_first_timestamp(&mut self.first_timestamp, record.timestamp);
        update_last_timestamp(&mut self.last_timestamp, record.timestamp);
        *self.payload_counts.entry(record.kind()).or_default() += 1;
    }

    fn push_payload(&mut self, payload: DataPayload<'_>, max_vector_dimensions: usize) {
        match payload {
            DataPayload::Video { width, height, .. } => {
                self.video.frames += 1;
                self.video.pixels += width as u64 * height as u64;
                self.video.max_width = self.video.max_width.max(width);
                self.video.max_height = self.video.max_height.max(height);
            }
            DataPayload::Audio {
                sample_rate,
                channels,
                samples_per_channel,
                ..
            } => {
                self.audio.frames += 1;
                self.audio.samples_per_channel += samples_per_channel as u64;
                self.audio.max_channels = self.audio.max_channels.max(channels);
                *self.audio.sample_rates.entry(sample_rate).or_default() += 1;
            }
            DataPayload::Text { text } => {
                self.text.segments += 1;
                self.text.bytes += text.len() as u64;
                self.text.chars += text.chars().count() as u64;
                self.text.words += text.split_whitespace().count() as u64;
            }
            DataPayload::Number(value) => self.numeric.push(value),
            DataPayload::Vector(values) => self.vector.push(values, max_vector_dimensions),
            DataPayload::Custom { .. } => {}
        }
    }

    fn finish(self) -> StreamSummary {
        let numeric = self.numeric.summary();
        StreamSummary {
            records: self.records,
            estimated_bytes: self.estimated_bytes,
            first_sequence: self.first_sequence,
            last_sequence: self.last_sequence,
            first_timestamp: self.first_timestamp,
            last_timestamp: self.last_timestamp,
            payload_counts: self.payload_counts,
            video: self.video,
            audio: self.audio,
            text: self.text,
            numeric: NumericSummary {
                count: numeric.count,
                finite_count: numeric.finite_count,
                non_finite_count: numeric.non_finite_count,
                min: numeric.min,
                max: numeric.max,
                mean: numeric.mean,
            },
            vector: self.vector.finish(),
        }
    }
}

#[derive(Debug, Default, Clone)]
struct VectorAccumulator {
    norm_stats: RunningStats,
    dimensions: Option<usize>,
    mismatched_dimensions: u64,
    tracked_dimensions: usize,
    tracked_mean_count: u64,
    mean: Vec<f64>,
}

impl VectorAccumulator {
    fn push(&mut self, values: &[f32], max_vector_dimensions: usize) {
        self.record_dimensions(values.len());

        let Some(norm) = finite_vector_norm(values) else {
            self.norm_stats.push(f64::NAN);
            return;
        };

        self.norm_stats.push(norm);
        self.track_mean(values, max_vector_dimensions);
    }

    fn record_dimensions(&mut self, dimensions: usize) {
        match self.dimensions {
            Some(current) if current != dimensions => self.mismatched_dimensions += 1,
            None => self.dimensions = Some(dimensions),
            _ => {}
        }
    }

    fn track_mean(&mut self, values: &[f32], max_vector_dimensions: usize) {
        if values.len() > max_vector_dimensions {
            return;
        }

        if self.mean.is_empty() {
            self.tracked_dimensions = values.len();
            self.mean.resize(values.len(), 0.0);
        }

        if self.tracked_dimensions != values.len() {
            return;
        }

        self.tracked_mean_count += 1;
        for (mean, value) in self.mean.iter_mut().zip(values) {
            let value = *value as f64;
            *mean += (value - *mean) / self.tracked_mean_count as f64;
        }
    }

    fn finish(self) -> VectorSummary {
        let summary = self.norm_stats.summary();
        VectorSummary {
            count: summary.count,
            finite_count: summary.finite_count,
            non_finite_count: summary.non_finite_count,
            dimensions: self.dimensions,
            mismatched_dimensions: self.mismatched_dimensions,
            tracked_dimensions: self.tracked_dimensions,
            tracked_mean_count: self.tracked_mean_count,
            mean: self.mean,
            min_norm: summary.min,
            max_norm: summary.max,
            mean_norm: summary.mean,
        }
    }
}

fn finite_vector_norm(values: &[f32]) -> Option<f64> {
    let mut norm_squared = 0.0;
    for value in values {
        let value = *value as f64;
        if !value.is_finite() {
            return None;
        }
        norm_squared += value * value;
    }
    Some(norm_squared.sqrt())
}

fn update_first_timestamp(target: &mut Option<Timestamp>, candidate: Option<Timestamp>) {
    let Some(candidate) = candidate else {
        return;
    };
    match target {
        Some(current) if current.seconds() <= candidate.seconds() => {}
        _ => *target = Some(candidate),
    }
}

fn update_last_timestamp(target: &mut Option<Timestamp>, candidate: Option<Timestamp>) {
    let Some(candidate) = candidate else {
        return;
    };
    match target {
        Some(current) if current.seconds() >= candidate.seconds() => {}
        _ => *target = Some(candidate),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::ts;

    #[test]
    fn count_buckets_aggregate_numbers_and_vectors() {
        let mut aggregator = BucketAggregator::new(BucketConfig::record_count(3).unwrap()).unwrap();

        assert!(aggregator
            .push(DataRecord::number("score", 0, Some(ts(0)), 1.0))
            .unwrap()
            .is_empty());
        assert!(aggregator
            .push(DataRecord::number("score", 1, Some(ts(1)), 3.0))
            .unwrap()
            .is_empty());

        let completed = aggregator
            .push(DataRecord::vector("embedding", 2, Some(ts(2)), &[1.0, 3.0]))
            .unwrap();

        assert_eq!(completed.len(), 1);
        let bucket = &completed[0];
        assert_eq!(bucket.records, 3);
        assert_eq!(bucket.streams["score"].numeric.mean, Some(2.0));
        assert_eq!(bucket.streams["embedding"].vector.mean, vec![1.0, 3.0]);
        assert!(aggregator.finish().is_none());
    }

    #[test]
    fn fixed_duration_buckets_flush_when_time_window_changes() {
        let config = BucketConfig::fixed_duration_seconds(2.0).unwrap();
        let mut aggregator = BucketAggregator::new(config).unwrap();

        assert!(aggregator
            .push(DataRecord::number("metric", 0, Some(ts(0)), 2.0))
            .unwrap()
            .is_empty());
        assert!(aggregator
            .push(DataRecord::number("metric", 1, Some(ts(1)), 4.0))
            .unwrap()
            .is_empty());

        let completed = aggregator
            .push(DataRecord::number("metric", 2, Some(ts(2)), 6.0))
            .unwrap();

        assert_eq!(completed.len(), 1);
        assert_eq!(completed[0].bucket_index, 0);
        assert_eq!(completed[0].records, 2);
        assert_eq!(completed[0].streams["metric"].numeric.mean, Some(3.0));

        let tail = aggregator.finish().unwrap();
        assert_eq!(tail.bucket_index, 1);
        assert_eq!(tail.records, 1);
    }

    #[test]
    fn byte_buckets_split_before_exceeding_target_size() {
        let mut aggregator = BucketAggregator::new(BucketConfig::byte_size(12).unwrap()).unwrap();

        assert!(aggregator
            .push(DataRecord::custom("blob", 0, None, "small", 8))
            .unwrap()
            .is_empty());

        let completed = aggregator
            .push(DataRecord::custom("blob", 1, None, "medium", 8))
            .unwrap();
        assert_eq!(completed.len(), 1);
        assert_eq!(completed[0].records, 1);
        assert_eq!(completed[0].estimated_bytes, 8);

        let completed = aggregator
            .push(DataRecord::custom("blob", 2, None, "large", 16))
            .unwrap();
        assert_eq!(completed.len(), 2);
        assert_eq!(completed[0].records, 1);
        assert_eq!(completed[1].estimated_bytes, 16);
        assert!(aggregator.finish().is_none());
    }

    #[test]
    fn vectors_over_dimension_limit_keep_norms_but_not_mean_vector() {
        let config = BucketConfig::record_count(1)
            .unwrap()
            .max_vector_dimensions(2);
        let mut aggregator = BucketAggregator::new(config).unwrap();

        let completed = aggregator
            .push(DataRecord::vector("embedding", 0, None, &[1.0, 2.0, 2.0]))
            .unwrap();

        let vector = &completed[0].streams["embedding"].vector;
        assert_eq!(vector.dimensions, Some(3));
        assert_eq!(vector.mean, Vec::<f64>::new());
        assert_eq!(vector.mean_norm, Some(3.0));
    }
}
