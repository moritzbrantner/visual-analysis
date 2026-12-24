//! Known identities and the search for the best match of an embedding.

use std::collections::BTreeMap;

use video_analysis_core::{DetectError, ObservationKind, Result};
use vision_core::IdentityMatch;

use crate::embedding::Embedding;
use crate::recognition_analyzer::{vision_error, visual_kind_from_observation};

#[derive(Debug, Clone, PartialEq)]
/// Data type for reference identity.
pub struct ReferenceIdentity {
    id: String,
    label: String,
    kind: ObservationKind,
    embeddings: Vec<Embedding>,
    attributes: BTreeMap<String, String>,
}

impl ReferenceIdentity {
    /// Creates a new value.
    pub fn new(id: impl Into<String>, label: impl Into<String>, kind: ObservationKind) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            kind,
            embeddings: Vec::new(),
            attributes: BTreeMap::new(),
        }
    }

    /// Returns this value with embedding.
    pub fn with_embedding(mut self, embedding: impl Into<Vec<f32>>) -> Result<Self> {
        self.add_embedding(embedding)?;
        Ok(self)
    }

    /// Returns attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Adds add embedding to this value.
    pub fn add_embedding(&mut self, embedding: impl Into<Vec<f32>>) -> Result<()> {
        let embedding = Embedding::new(embedding)?;
        if let Some(dimensions) = self.dimensions() {
            if dimensions != embedding.dimensions() {
                return Err(DetectError::InvalidArgument(format!(
                    "reference `{}` has mixed embedding dimensions: {} != {}",
                    self.id,
                    dimensions,
                    embedding.dimensions()
                )));
            }
        }
        self.embeddings.push(embedding);
        Ok(())
    }

    /// Returns identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Returns label.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Returns kind.
    pub fn kind(&self) -> &ObservationKind {
        &self.kind
    }

    /// Returns embeddings.
    pub fn embeddings(&self) -> &[Embedding] {
        &self.embeddings
    }

    /// Returns attributes.
    pub fn attributes(&self) -> &BTreeMap<String, String> {
        &self.attributes
    }

    /// Returns dimensions.
    pub fn dimensions(&self) -> Option<usize> {
        self.embeddings.first().map(Embedding::dimensions)
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
/// Data type for reference library.
pub struct ReferenceLibrary {
    identities: BTreeMap<String, ReferenceIdentity>,
    dimensions: Option<usize>,
}

impl ReferenceLibrary {
    /// Creates a new value.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds add identity to this value.
    pub fn add_identity(&mut self, identity: ReferenceIdentity) -> Result<()> {
        if identity.id().is_empty() {
            return Err(DetectError::InvalidArgument(
                "reference id must not be empty".to_string(),
            ));
        }
        if identity.label().is_empty() {
            return Err(DetectError::InvalidArgument(
                "reference label must not be empty".to_string(),
            ));
        }
        let dimensions = identity.dimensions().ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "reference `{}` must contain at least one embedding",
                identity.id()
            ))
        })?;
        self.validate_dimensions(dimensions)?;
        if self.identities.contains_key(identity.id()) {
            return Err(DetectError::InvalidArgument(
                "duplicate reference id".to_string(),
            ));
        }
        self.identities.insert(identity.id().to_string(), identity);
        self.dimensions = Some(dimensions);
        Ok(())
    }

    /// Adds add reference to this value.
    pub fn add_reference(
        &mut self,
        id: impl Into<String>,
        label: impl Into<String>,
        kind: ObservationKind,
        embedding: impl Into<Vec<f32>>,
    ) -> Result<()> {
        let identity = ReferenceIdentity::new(id, label, kind).with_embedding(embedding)?;
        self.add_identity(identity)
    }

    /// Adds add sample to this value.
    pub fn add_sample(&mut self, id: &str, embedding: impl Into<Vec<f32>>) -> Result<()> {
        let embedding = Embedding::new(embedding)?;
        self.validate_dimensions(embedding.dimensions())?;
        let identity = self
            .identities
            .get_mut(id)
            .ok_or_else(|| DetectError::InvalidArgument(format!("unknown reference id `{id}`")))?;
        identity.embeddings.push(embedding);
        Ok(())
    }

    /// Returns identity.
    pub fn identity(&self, id: &str) -> Option<&ReferenceIdentity> {
        self.identities.get(id)
    }

    /// Returns identities.
    pub fn identities(&self) -> impl Iterator<Item = &ReferenceIdentity> {
        self.identities.values()
    }

    /// Returns len.
    pub fn len(&self) -> usize {
        self.identities.len()
    }

    /// Returns whether is empty.
    pub fn is_empty(&self) -> bool {
        self.identities.is_empty()
    }

    /// Returns dimensions.
    pub fn dimensions(&self) -> Option<usize> {
        self.dimensions
    }

    /// Returns search.
    pub fn search(
        &self,
        embedding: &Embedding,
        kind: Option<&ObservationKind>,
        options: &MatchOptions,
    ) -> Result<Vec<RecognitionMatch>> {
        options.validate()?;
        self.validate_dimensions(embedding.dimensions())?;

        let mut matches = Vec::new();
        for identity in self.identities.values() {
            if kind
                .map(|candidate_kind| identity.kind() != candidate_kind)
                .unwrap_or(false)
            {
                continue;
            }
            let Some(score) = best_identity_score(identity, embedding)? else {
                continue;
            };
            if score < options.min_score {
                continue;
            }
            matches.push(RecognitionMatch {
                reference_id: identity.id().to_string(),
                label: identity.label().to_string(),
                kind: identity.kind().clone(),
                score,
                attributes: identity.attributes().clone(),
            });
        }

        matches.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.reference_id.cmp(&right.reference_id))
        });
        matches.truncate(options.max_results);
        Ok(matches)
    }

    fn validate_dimensions(&self, dimensions: usize) -> Result<()> {
        if let Some(expected) = self.dimensions {
            if expected != dimensions {
                return Err(DetectError::InvalidArgument(format!(
                    "embedding dimensions differ from reference library: {dimensions} != {expected}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for match options.
pub struct MatchOptions {
    /// The min score value.
    pub min_score: f32,
    /// The max results value.
    pub max_results: usize,
}

impl MatchOptions {
    /// Creates a new value.
    pub fn new(min_score: f32) -> Result<Self> {
        let options = Self {
            min_score,
            ..Self::default()
        };
        options.validate()?;
        Ok(options)
    }

    /// Returns max results.
    pub fn max_results(mut self, value: usize) -> Self {
        self.max_results = value;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.min_score.is_finite() || !(-1.0..=1.0).contains(&self.min_score) {
            return Err(DetectError::InvalidArgument(
                "minimum recognition score must be finite and between -1.0 and 1.0".to_string(),
            ));
        }
        if self.max_results == 0 {
            return Err(DetectError::InvalidArgument(
                "max recognition results must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }
}

impl Default for MatchOptions {
    fn default() -> Self {
        Self {
            min_score: 0.75,
            max_results: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for recognition match.
pub struct RecognitionMatch {
    /// The reference identifier value.
    pub reference_id: String,
    /// Label assigned to this value.
    pub label: String,
    /// The kind value.
    pub kind: ObservationKind,
    /// Score assigned to this value.
    pub score: f32,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl RecognitionMatch {
    /// Converts this recognition result into a shared visual identity match.
    pub fn to_identity_match(&self) -> Result<IdentityMatch> {
        let mut visual = IdentityMatch::new(self.reference_id.clone(), self.score)
            .map_err(vision_error)?
            .kind(visual_kind_from_observation(&self.kind))
            .map_err(vision_error)?;
        if !self.label.trim().is_empty() {
            visual = visual.label(self.label.clone()).map_err(vision_error)?;
        }
        visual.attributes = self.attributes.clone();
        Ok(visual)
    }
}

impl TryFrom<RecognitionMatch> for IdentityMatch {
    type Error = DetectError;

    fn try_from(value: RecognitionMatch) -> std::result::Result<Self, Self::Error> {
        value.to_identity_match()
    }
}

impl TryFrom<&RecognitionMatch> for IdentityMatch {
    type Error = DetectError;

    fn try_from(value: &RecognitionMatch) -> std::result::Result<Self, Self::Error> {
        value.to_identity_match()
    }
}

fn best_identity_score(identity: &ReferenceIdentity, embedding: &Embedding) -> Result<Option<f32>> {
    let mut best = None;
    for reference_embedding in identity.embeddings() {
        let score = reference_embedding.cosine_similarity(embedding)?;
        best = Some(best.map(|value: f32| value.max(score)).unwrap_or(score));
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::library;

    #[test]
    fn search_returns_nearest_reference() {
        let library = library();
        let query = Embedding::new([0.9, 0.1]).unwrap();
        let options = MatchOptions::new(0.7).unwrap();

        let matches = library
            .search(&query, Some(&ObservationKind::Face), &options)
            .unwrap();

        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].reference_id, "einstein");
        assert!(matches[0].score > 0.99);
    }

    #[test]
    fn search_filters_by_observation_kind() {
        let library = library();
        let query = Embedding::new([1.0, 0.0]).unwrap();

        let matches = library
            .search(
                &query,
                Some(&ObservationKind::Object),
                &MatchOptions::default(),
            )
            .unwrap();

        assert!(matches.is_empty());
    }

    #[test]
    fn library_rejects_dimension_mismatches() {
        let mut library = library();

        let err = library
            .add_reference("short", "Short", ObservationKind::Face, [1.0])
            .unwrap_err();

        assert!(err.to_string().contains("embedding dimensions differ"));
    }

    #[test]
    fn extra_reference_samples_improve_best_score() {
        let mut library = library();
        library.add_sample("einstein", [0.7, 0.7]).unwrap();
        let query = Embedding::new([0.7, 0.7]).unwrap();

        let matches = library
            .search(
                &query,
                Some(&ObservationKind::Face),
                &MatchOptions::default(),
            )
            .unwrap();

        assert_eq!(matches[0].reference_id, "einstein");
        assert!(matches[0].score > 0.999);
    }
}
